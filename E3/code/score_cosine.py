#!/usr/bin/env python3
# Frozen all-MiniLM-L6-v2 cosine scoring: official single-window and full-coverage chunk-mean.
import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT.parent))
import baseline_common as bc


def mean_pool(last_hidden, mask):
    m = mask.unsqueeze(-1).to(dtype=last_hidden.dtype)
    return (last_hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)


def all_unit_embeddings(model, tok, texts, max_length, batch_size, device, torch):
    out = []
    for start in range(0, len(texts), batch_size):
        block = texts[start:start + batch_size]
        enc = tok(block, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            hidden = model(**enc).last_hidden_state
        emb = torch.nn.functional.normalize(mean_pool(hidden, enc["attention_mask"]), p=2, dim=1)
        out.append(emb.cpu().to(torch.float64).numpy())
    return np.concatenate(out, axis=0)


def full_windows(tok, text, capacity):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    starts = bc.window_starts(len(ids), capacity, capacity // 2)
    return [ids[s:s + capacity] for s in starts]


def token_window_coverage(n_tokens, capacity, step):
    starts = bc.window_starts(n_tokens, capacity, step)
    covered = bytearray(n_tokens)
    for s in starts:
        for j in range(s, min(s + capacity, n_tokens)):
            covered[j] = 1
    return float(sum(covered) / n_tokens)


def all_full_document_vectors(model, tok, texts, max_length, capacity, batch_size, device, torch):
    # Input ids are built directly from the official tokenizer's content ids and special tokens.
    windows = []
    owner = []
    starts = []
    for i, text in enumerate(texts):
        ws = full_windows(tok, text, capacity)
        starts.append(len(ws))
        for w in ws:
            windows.append(tok.build_inputs_with_special_tokens(w))
            owner.append(i)
    if any(len(w) > max_length for w in windows):
        raise ValueError("full window exceeds model input length")
    parts = [None] * len(texts)
    for start in range(0, len(windows), batch_size):
        block = windows[start:start + batch_size]
        ml = max(len(x) for x in block)
        pad_id = tok.pad_token_id
        ids = torch.full((len(block), ml), pad_id, dtype=torch.long)
        mask = torch.zeros((len(block), ml), dtype=torch.long)
        for j, x in enumerate(block):
            ids[j, :len(x)] = torch.tensor(x, dtype=torch.long)
            mask[j, :len(x)] = 1
        ids = ids.to(device); mask = mask.to(device)
        with torch.inference_mode():
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
        emb = torch.nn.functional.normalize(mean_pool(hidden, mask), p=2, dim=1)
        parts[start:start + len(block)] = emb.cpu().to(torch.float64).numpy()
    out = []
    offsets = np.concatenate(([0], np.cumsum(starts)))
    for i in range(len(texts)):
        # Mean of unit-normalized window vectors, then L2 normalization.
        vecs = parts[offsets[i]:offsets[i + 1]]
        v = np.mean(vecs, axis=0)
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        out.append(v)
    return np.stack(out, axis=0), np.asarray(starts, dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(E3_ROOT / "configs" / "cosine.json"))
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--repeat-id", type=int, default=1, choices=[1, 2])
    args = ap.parse_args()
    cfg = bc.read_json(args.config)
    inputs_manifest = bc.read_json(E3_ROOT / "results" / "input_manifest.json")
    inputs = bc.load_inputs(args.split)
    import hashlib
    h = hashlib.sha256()
    for r in inputs:
        h.update((str(r["row_id"]) + "\t" + r["Paper_id"] + "\t" + str(r["label"]) + "\t" + r["paper_text"] + "\t" + r["review_text"] + "\n").encode("utf-8"))
    if h.hexdigest() != inputs_manifest["splits"][args.split]["canonical_content_sha256"]:
        raise ValueError("input hash mismatch")
    model_dir = E3_ROOT / cfg["model_dir_relpath"]
    weight = model_dir / cfg["weight_file"]
    if not weight.exists() or weight.stat().st_size != cfg["weight_bytes"] or bc.sha256_file(weight) != cfg["weight_sha256"]:
        raise ValueError("model weight missing or hash mismatch")
    import torch
    from transformers import AutoTokenizer, AutoModel
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()
    suffix = "" if args.repeat_id == 1 else "_repeat2"
    sdir = E3_ROOT / "scores"
    single_path = sdir / f"cosine_single_{args.split}{suffix}.csv"
    full_path = sdir / f"cosine_full_{args.split}{suffix}.csv"
    if args.repeat_id == 1 and single_path.exists() and full_path.exists():
        print("COSINE_ALREADY_COMPLETE", args.split, flush=True); return
    t0 = time.time()
    # Paper_id alone is not unique for paper text in this dataset: cache by the canonical text actually seen by each row.
    paper_texts = list(dict.fromkeys(r["paper_text"] for r in inputs))
    paper_index = {t: i for i, t in enumerate(paper_texts)}
    review_texts = [r["review_text"] for r in inputs]
    # Official single-window baseline: exact same weight, default max_seq_length=256, no windowing.
    pe_s = all_unit_embeddings(model, tok, paper_texts, cfg["single_max_length"], cfg["batch_size"], device, torch)
    re_s = all_unit_embeddings(model, tok, review_texts, cfg["single_max_length"], cfg["batch_size"], device, torch)
    single_rows = []
    for r, e in zip(inputs, re_s):
        c = float((e * pe_s[paper_index[r["paper_text"]]]).sum())
        if not math.isfinite(c) or c < -1.000001 or c > 1.000001:
            raise ValueError("cosine out of range")
        single_rows.append({"row_id": r["row_id"], "Paper_id": r["Paper_id"], "split": args.split, "cosine": repr(c), "fake_score": repr(1.0 - c)})
    bc.write_csv(single_path, ["row_id", "Paper_id", "split", "cosine", "fake_score"], single_rows)
    print(f"cosine_single {args.split} done n={len(single_rows)} t={time.time()-t0:.1f}s", flush=True)
    # Full-coverage baseline: official tokenizer content windows, official encoder, mean normalized chunk vectors.
    pe_f, pc = all_full_document_vectors(model, tok, paper_texts, cfg["single_max_length"], cfg["full_content_capacity"], cfg["batch_size"], device, torch)
    re_f, rc = all_full_document_vectors(model, tok, review_texts, cfg["single_max_length"], cfg["full_content_capacity"], cfg["batch_size"], device, torch)
    full_rows = []
    for i, (r, e) in enumerate(zip(inputs, re_f)):
        pi = paper_index[r["paper_text"]]
        c = float((e * pe_f[pi]).sum())
        if not math.isfinite(c) or c < -1.000001 or c > 1.000001:
            raise ValueError("cosine out of range")
        full_rows.append({"row_id": r["row_id"], "Paper_id": r["Paper_id"], "split": args.split, "cosine": repr(c), "fake_score": repr(1.0 - c), "n_paper_windows": int(pc[pi]), "n_review_windows": int(rc[i])})
    bc.write_csv(full_path, ["row_id", "Paper_id", "split", "cosine", "fake_score", "n_paper_windows", "n_review_windows"], full_rows)
    # Audit coverage and per-variant summaries.
    review_ids = [tok(x, add_special_tokens=False)["input_ids"] for x in review_texts]
    paper_ids = [tok(x, add_special_tokens=False)["input_ids"] for x in paper_texts]
    single_review_over = [len(x) + 2 > int(cfg["single_max_length"]) for x in review_ids]
    single_paper_over_row = [len(paper_ids[paper_index[r["paper_text"]]]) + 2 > int(cfg["single_max_length"]) for r in inputs]
    rcov = [token_window_coverage(len(x), int(cfg["full_content_capacity"]), int(cfg["full_step"])) for x in review_ids]
    pcov = [token_window_coverage(len(x), int(cfg["full_content_capacity"]), int(cfg["full_step"])) for x in paper_ids]
    audit = {"split": args.split, "repeat_id": args.repeat_id, "n": len(inputs), "n_unique_papers": len({r["Paper_id"] for r in inputs}), "n_unique_paper_texts": len(paper_texts), "mean_review_windows": float(rc.mean()), "max_review_windows": int(rc.max()), "mean_paper_windows": float(pc.mean()), "max_paper_windows": int(pc.max()), "single_truncated_review_over_256": int(sum(single_review_over)), "single_truncated_paper_over_256": int(sum(single_paper_over_row)), "single_any_side_truncated_rows": int(sum(a or b for a, b in zip(single_review_over, single_paper_over_row))), "full_review_token_coverage_min": float(min(rcov)), "full_paper_token_coverage_min": float(min(pcov)), "full_coverage": float(min(min(rcov), min(pcov))), "seconds": round(time.time() - t0, 1), "model_id": cfg["model_id"], "revision": cfg["revision"]}
    bc.write_json(E3_ROOT / "results" / f"cosine_audit_{args.split}{suffix}.json", audit)
    print("COSINE_OK", args.split, "single", len(single_rows), "full", len(full_rows), "mean_windows", round(float(rc.mean()), 2), "t", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
