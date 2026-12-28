#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoTokenizer


E7_ROOT = Path("/workspace/trustreview/E7")
E1_ROOT = Path("/workspace/trustreview/E1")
sys.path.insert(0, str(E1_ROOT / "code"))
import e1_modeling as em
from e1_common import normalize_review, token_coverage_ok, window_starts

TZ = timezone(timedelta(hours=8))
MAX_LENGTH = 512
STEP = 255
BATCH_SIZE = 256
MODEL_LRS = {"deberta_v3_large": "1e-5", "roberta_large": "2e-5"}


def sha256_file(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def build_windows(texts, labels, tokenizer, out_path):
    n_special = tokenizer.num_special_tokens_to_add(pair=False)
    capacity = MAX_LENGTH - n_special
    if capacity != 510:
        raise ValueError("unexpected E1 content capacity {}".format(capacity))
    token_ids = []
    for start in range(0, len(texts), BATCH_SIZE):
        enc = tokenizer(texts[start:start + BATCH_SIZE], add_special_tokens=False, truncation=False,
                        padding=False, return_attention_mask=False, return_token_type_ids=False)
        token_ids.extend(enc["input_ids"])
    if len(token_ids) != len(texts) or any(len(x) == 0 for x in token_ids):
        raise ValueError("tokenization count or empty token sequence")
    lengths = np.asarray([len(x) for x in token_ids], dtype=np.int32)
    all_starts, counts = [], np.empty(len(texts), dtype=np.int32)
    for i, toks in enumerate(token_ids):
        starts = window_starts(len(toks), capacity, STEP)
        if not token_coverage_ok(len(toks), starts, capacity):
            raise ValueError("window not fully covered for review {}".format(i))
        all_starts.append(starts)
        counts[i] = len(starts)
    total_windows = int(counts.sum())
    dense = np.zeros((total_windows, capacity), dtype=np.int32)
    win_lengths = np.empty(total_windows, dtype=np.int16)
    win_row = np.empty(total_windows, dtype=np.int32)
    k = 0
    for i, (toks, starts) in enumerate(zip(token_ids, all_starts)):
        for s in starts:
            w = np.asarray(toks[s:s + capacity], dtype=np.int32)
            dense[k, :len(w)] = w
            win_lengths[k] = len(w)
            win_row[k] = i
            k += 1
    if k != total_windows:
        raise ValueError("window count mismatch")
    offsets = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(counts, dtype=np.int64)])
    labels = np.asarray(labels, dtype=np.int64)
    split_code = np.full(len(texts), 2, dtype=np.int8)
    np.savez_compressed(str(out_path), tokens=dense, lengths=win_lengths, row_id=win_row,
                        review_offsets=offsets, review_token_lengths=lengths, labels=labels,
                        split_code=split_code, capacity=np.int32(capacity), step=np.int32(STEP),
                        bos_id=np.int32(tokenizer.cls_token_id), eos_id=np.int32(tokenizer.sep_token_id),
                        pad_id=np.int32(tokenizer.pad_token_id))
    return {"capacity": int(capacity), "step": STEP, "total_windows": total_windows,
            "n_reviews": int(len(texts)), "n_multi_window_reviews": int((counts > 1).sum()),
            "max_windows_per_review": int(counts.max()), "min_token_length": int(lengths.min()),
            "median_token_length": float(np.median(lengths)), "max_token_length": int(lengths.max()),
            "total_tokens": int(lengths.sum()), "cache_path": str(out_path),
            "cache_sha256": sha256_file(out_path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(E7_ROOT / "results" / "E7_external_manifest.csv"))
    ap.add_argument("--texts", default=str(E7_ROOT / "work" / "E7_external_texts.jsonl"))
    ap.add_argument("--out-dir", default=str(E7_ROOT / "results"))
    ap.add_argument("--work-dir", default=str(E7_ROOT / "work"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    work = Path(args.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable on E1 server")
    print("E1_CUDA", torch.cuda.get_device_name(0), torch.__version__, flush=True)

    manifest = pd.read_csv(args.manifest)
    text_rows = [json.loads(x) for x in Path(args.texts).read_text(encoding="utf-8").splitlines() if x.strip()]
    texts_df = pd.DataFrame(text_rows)
    df = manifest.merge(texts_df[["review_uid", "review_text"]], on="review_uid", how="left", validate="one_to_one")
    if len(df) != 380 or df["review_text"].isna().any():
        raise ValueError("external manifest/text mismatch")
    texts = [normalize_review(x) for x in df["review_text"].tolist()]
    labels = df["expert_label"].to_numpy(dtype=np.int64)
    if len(texts) != 380 or int(labels.sum()) != 272:
        raise ValueError("external label count mismatch")

    arrays = {"labels": labels, "seeds": np.arange(5, dtype=np.int64),
              "review_uid": np.asarray(df["review_uid"].astype(str).tolist(), dtype="U")}
    audit = {
        "created_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "all_passed": True, "n_reviews": 380, "n_papers": 100, "n_labels_positive": 272,
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "transformers": transformers.__version__,
        "manifest_sha256": sha256_file(args.manifest), "texts_sha256": sha256_file(args.texts),
        "models": {},
    }
    for model_key in ["deberta_v3_large", "roberta_large"]:
        cfg_path = E1_ROOT / "configs" / (model_key + ".json")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg["model_key"] != model_key or cfg["seeds"] != [0, 1, 2, 3, 4]:
            raise ValueError("unexpected E1 config")
        lr_slug = cfg["selected_learning_rate_slug"]
        if lr_slug != MODEL_LRS[model_key]:
            raise ValueError("locked E1 learning rate slug mismatch")
        seed0_ckpt = E1_ROOT / "runs" / model_key / ("lr_" + lr_slug) / "seed_0" / "best_checkpoint"
        tokenizer = AutoTokenizer.from_pretrained(str(seed0_ckpt), local_files_only=True)
        cache_path = work / ("E7_external_e1_{}_windows.npz".format(model_key))
        win = build_windows(texts, labels, tokenizer, cache_path)
        ds = em.WindowDataset(str(cache_path))
        test_idx = ds.split_indices["test"]
        if not np.array_equal(test_idx, np.arange(380)):
            raise ValueError("window dataset test index mismatch")
        print("E1_WINDOWS_DONE", model_key, json.dumps(win), flush=True)
        model_audit = dict(win, config_path=str(cfg_path), config_sha256=sha256_file(str(cfg_path)),
                           selected_learning_rate=float(cfg["selected_learning_rate"]),
                           selected_learning_rate_slug=lr_slug, seeds=[])
        logits_all, prob_all = [], []
        for seed in range(5):
            ts = time.time()
            ckpt = E1_ROOT / "runs" / model_key / ("lr_" + lr_slug) / ("seed_" + str(seed)) / "best_checkpoint"
            if not ckpt.is_dir():
                raise FileNotFoundError(str(ckpt))
            em.configure_determinism(seed, cfg.get("determinism_mode", "off"))
            model = em.load_saved_model(str(ckpt), attention_implementation=cfg["attention_implementation"])
            device = torch.device("cuda")
            model.to(device).eval()
            logits, order = em.predict_reviews(
                model, ds, test_idx, device, max_reviews=int(cfg["eval_batch_max_reviews"]),
                max_windows=int(cfg["eval_batch_max_windows"]), use_bf16=True)
            if not np.array_equal(order, test_idx):
                raise ValueError("external prediction order mismatch {}".format(seed))
            logits = np.asarray(logits, dtype=np.float64)
            probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()[:, 1].astype(np.float64)
            if not np.isfinite(logits).all() or not np.isfinite(probs).all():
                raise ValueError("non-finite E1 prediction")
            logits_all.append(logits.astype(np.float32))
            prob_all.append(probs.astype(np.float32))
            ckpt_files = sorted(p.name for p in ckpt.iterdir())
            row = {"seed": seed, "checkpoint_dir": str(ckpt),
                   "model_safetensors_sha256": sha256_file(str(ckpt / "model.safetensors")),
                   "model_safetensors_bytes": (ckpt / "model.safetensors").stat().st_size,
                   "tokenizer_json_sha256": sha256_file(str(ckpt / "tokenizer.json")),
                   "files": ckpt_files, "seconds": round(time.time() - ts, 2),
                   "prob_fake_min": float(probs.min()), "prob_fake_max": float(probs.max())}
            model_audit["seeds"].append(row)
            print("E1_SEED_DONE", model_key, json.dumps(row), flush=True)
            del model
            torch.cuda.empty_cache()
        arrays[model_key + "_logits"] = np.stack(logits_all, axis=0)
        arrays[model_key + "_prob"] = np.stack(prob_all, axis=0)
        audit["models"][model_key] = model_audit
        print("E1_MODEL_DONE", model_key, flush=True)

    pred_path = out / "E7_external_e1_predictions.npz"
    np.savez_compressed(str(pred_path), **arrays)
    audit["predictions_sha256"] = sha256_file(str(pred_path))
    audit["elapsed_seconds"] = round(time.time() - t0, 2)
    (out / "E7_e1_external_inference_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E1_EXTERNAL_INFERENCE_DONE", json.dumps({"elapsed_seconds": audit["elapsed_seconds"],
          "predictions_sha256": audit["predictions_sha256"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
