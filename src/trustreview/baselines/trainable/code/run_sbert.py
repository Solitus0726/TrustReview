#!/usr/bin/env python3
"""E10 priority runner for frozen MiniLM bi-encoder + trainable task head.

The official sentence-transformers v6.3.0 library is used only to compute the
two frozen 384-dimensional embeddings.  Only the small task head is trained,
with five seeds and early stopping on the target validation split.
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e10_common import (
    DEFAULT_MANIFEST, DEFAULT_META, DEFAULT_SOURCE_CSV, DEFAULT_SOURCE_SPLIT,
    DEFAULT_TARGET_TEXTS, E10_ROOT, SEEDS, atomic_savez, atomic_torch_save,
    binary_metrics, capture_rng, finalize_run, read_json, restore_rng,
    save_test_predictions, scalar_logit_to_two, seed_everything,
    selection_score, sha256_file, target_uids, to_cpu, torch_load, validate_context,
)


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DEFAULT_CACHE = E10_ROOT / "cache" / "sbert_fixed_B_all-MiniLM-L6-v2_1110a243.npz"


def normalize_text(value):
    if value is None:
        return ""
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


def read_csv(path):
    csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_examples(args):
    split = read_csv(args.source_split)
    if len(split) != 13747 or [int(row["row_id"]) for row in split] != list(range(13747)):
        raise ValueError("unexpected E1 split order")
    source_train = sorted(
        (int(row["row_id"]) for row in split if row["split"] == "train")
    )
    if len(source_train) != 9629:
        raise ValueError("unexpected source train count")
    source_train_set = set(source_train)
    rows = {}
    with open(args.source_csv, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for i, row in enumerate(reader):
            if i in source_train_set:
                rows[i] = row
    if len(rows) != 9629:
        raise ValueError("source CSV does not match E1 row ids")

    with open(args.target_texts, "r", encoding="utf-8") as handle:
        target_raw = [json.loads(line) for line in handle if line.strip()]
    if len(target_raw) != 380 or len({str(x["review_uid"]) for x in target_raw}) != 380:
        raise ValueError("unexpected target text table")
    target_by_uid = {str(x["review_uid"]): x for x in target_raw}
    manifest = read_csv(args.manifest)
    fixed_b = [
        row for row in manifest
        if row["task"] == "fixed" and row["protocol"] == "B" and as_bool(row["included"])
    ]
    if len(fixed_b) != 299:
        raise ValueError("unexpected fixed B included count: %d" % len(fixed_b))
    target_by_uid_manifest = {str(row["review_uid"]): row for row in fixed_b}
    if len(target_by_uid_manifest) != len(fixed_b):
        raise ValueError("duplicate manifest review_uid")

    examples = []
    for row_id in source_train:
        row = rows[row_id]
        review = normalize_text(row["review"])
        title = normalize_text(row["title"])
        abstract = normalize_text(row["abstract"])
        paper_text = (title + (" " + abstract if abstract else "")).strip()
        if not review or not paper_text:
            raise ValueError("empty source review/paper text at row %d" % row_id)
        examples.append({
            "review_uid": "S%d" % row_id,
            "paper_uid": str(row["Paper_id"]),
            "label": int(row["label"]),
            "role": "train",
            "review_text": review,
            "paper_text": paper_text,
        })

    # The E8 graph target block is ordered by review_uid. Use exactly that order.
    target_order = sorted(target_by_uid_manifest.keys())
    for uid in target_order:
        row = target_by_uid_manifest[uid]
        item = target_by_uid[uid]
        review = normalize_text(item["review_text"])
        title = normalize_text(item["title"])
        abstract = normalize_text(item["abstract"])
        paper_text = (title + (" " + abstract if abstract else "")).strip()
        if not review or not paper_text:
            raise ValueError("empty target review/paper text for %s" % uid)
        flags = [
            as_bool(row["use_for_train"]),
            as_bool(row["use_for_val"]),
            as_bool(row["use_for_test"]),
        ]
        if sum(flags) != 1:
            raise ValueError("target %s has competing split flags" % uid)
        role = ("train", "val", "test")[flags.index(True)]
        examples.append({
            "review_uid": uid,
            "paper_uid": str(item["paper_uid"]),
            "label": int(row["expert_label"]),
            "role": role,
            "review_text": review,
            "paper_text": paper_text,
        })
    roles = np.asarray([example["role"] for example in examples])
    if [int((roles == name).sum()) for name in ("train", "val", "test")] != [9814, 56, 58]:
        raise ValueError("SBERT role counts do not match E8-B")
    if len({example["review_uid"] for example in examples}) != len(examples):
        raise ValueError("duplicate example review_uid")
    return examples, roles


def build_original_examples(args):
    split = read_csv(args.source_split)
    rows = read_csv(args.source_csv)
    if len(split) != 13747 or len(rows) != 13747:
        raise ValueError("unexpected original dataset size")
    role_map = {"train": "train", "validation": "val", "test": "test"}
    examples = []
    for i, (row, sp) in enumerate(zip(rows, split)):
        if int(sp["row_id"]) != i:
            raise ValueError("E1 split row_id is not identity")
        if str(row["Paper_id"]) != str(sp["Paper_id"]) or int(row["label"]) != int(sp["label"]):
            raise ValueError("source CSV and E1 split disagree at row %d" % i)
        review = normalize_text(row["review"])
        title = normalize_text(row["title"])
        abstract = normalize_text(row["abstract"])
        paper_text = (title + (" " + abstract if abstract else "")).strip()
        if not review or not paper_text:
            raise ValueError("empty original review/paper text at row %d" % i)
        role = role_map.get(sp["split"])
        if role is None:
            raise ValueError("unknown original split at row %d" % i)
        examples.append({
            "review_uid": "S%d" % i, "paper_uid": str(row["Paper_id"]),
            "label": int(row["label"]), "role": role,
            "review_text": review, "paper_text": paper_text,
        })
    roles = np.asarray([example["role"] for example in examples])
    if [int((roles == name).sum()) for name in ("train", "val", "test")] != [9629, 2051, 2067]:
        raise ValueError("SBERT original role counts do not match E1")
    if len({example["review_uid"] for example in examples}) != len(examples):
        raise ValueError("duplicate original review_uid")
    return examples, roles


def text_digest(examples):
    digest = hashlib.sha256()
    for example in examples:
        digest.update(example["review_uid"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(example["review_text"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(example["paper_text"].encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


class TaskHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super(TaskHead, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features):
        return self.net(features).squeeze(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--embedding-cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--encode-batch-size", type=int, default=128)
    parser.add_argument("--source-csv", default=str(DEFAULT_SOURCE_CSV))
    parser.add_argument("--source-split", default=str(DEFAULT_SOURCE_SPLIT))
    parser.add_argument("--target-texts", default=str(DEFAULT_TARGET_TEXTS))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--meta", default=str(DEFAULT_META))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dataset", choices=["e8b", "original"], default="e8b")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "complete.json").exists() and (run_dir / "result.json").exists():
        print("ALREADY_COMPLETE", str(run_dir), flush=True)
        return
    t_wall = time.time()
    torch.set_num_threads(int(args.threads))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    meta = read_json(args.meta)
    context, protocol = validate_context(meta)
    if args.dataset == "original":
        examples, roles = build_original_examples(args)
        expected_roles = [9629, 2051, 2067]
        expected_context = "original_fixed"
    else:
        examples, roles = build_examples(args)
        expected_roles = [9814, 56, 58]
        expected_context = "fixed"
    if context != expected_context:
        raise ValueError("SBERT dataset and meta context disagree")
    if [int((roles == name).sum()) for name in ("train", "val", "test")] != expected_roles:
        raise ValueError("SBERT role counts disagree with selected dataset")
    digest = text_digest(examples)
    cache_path = Path(args.embedding_cache) if args.embedding_cache else None
    cache_meta = {
        "model": args.model, "revision": args.revision,
        "task": "E8-B semantic twin" if args.dataset == "e8b" else "original_fixed semantic twin",
        "normalize_embeddings": True, "text_digest": digest, "n": len(examples),
        "paper_format": "normalized title + space + normalized abstract",
        "review_format": "normalized full review text",
        "source": "sentence-transformers v6.3.0 SentenceTransformer.encode",
    }
    loaded = False
    review_emb = paper_emb = None
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            stored = json.loads(str(cache["meta"].item()))
            if stored != cache_meta:
                raise ValueError("embedding cache metadata differs from current texts/model")
            review_emb = np.array(cache["review_emb"], dtype=np.float32, copy=True)
            paper_emb = np.array(cache["paper_emb"], dtype=np.float32, copy=True)
        loaded = True
    if not loaded:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(
            args.model, revision=args.revision, device=str(device),
            local_files_only=bool(args.local_files_only),
        )
        encoder.eval()
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        # encode() in v6.3.0 is decorated with torch.inference_mode().
        review_emb = np.asarray(encoder.encode(
            [x["review_text"] for x in examples],
            batch_size=int(args.encode_batch_size), convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=True, device=str(device),
        ), dtype=np.float32)
        paper_emb = np.asarray(encoder.encode(
            [x["paper_text"] for x in examples],
            batch_size=int(args.encode_batch_size), convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=True, device=str(device),
        ), dtype=np.float32)
        del encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if cache_path is not None:
            atomic_savez(
                cache_path, review_emb=review_emb, paper_emb=paper_emb,
                meta=np.asarray(json.dumps(cache_meta, ensure_ascii=False)),
            )
    if review_emb is None or paper_emb is None:
        raise RuntimeError("embedding cache was not populated")
    if review_emb.shape != paper_emb.shape or review_emb.shape[0] != len(examples):
        raise ValueError("invalid cached embedding shape")
    if not np.isfinite(review_emb).all() or not np.isfinite(paper_emb).all():
        raise ValueError("non-finite SBERT embedding")
    embedding_dim = int(review_emb.shape[1])

    labels = np.asarray([x["label"] for x in examples], dtype=np.int64)
    train_ids_np = np.flatnonzero(roles == "train").astype(np.int64)
    val_ids_np = np.flatnonzero(roles == "val").astype(np.int64)
    test_ids_np = np.flatnonzero(roles == "test").astype(np.int64)
    test_review_ids = np.asarray(
        [int(meta["target_node_base"]) + {
            str(uid): i for i, uid in enumerate(meta["target_order"])
        }[examples[i]["review_uid"]] for i in test_ids_np],
        dtype=np.int64,
    )
    test_uids = [examples[i]["review_uid"] for i in test_ids_np]
    if target_uids(meta, test_review_ids) != test_uids:
        raise ValueError("SBERT target order does not match E8 graph metadata")

    run_config = {
        "method": "sbert", "method_label": 'SBERT(all-MiniLM-L6-v2, frozen encoder + task head)',
        "context": context, "protocol": protocol, "seed": int(args.seed),
        "model": args.model, "revision": args.revision,
        "epochs": int(args.epochs), "patience": int(args.patience),
        "batch_size": int(args.batch_size), "hidden_dim": int(args.hidden_dim),
        "dropout": float(args.dropout), "lr": float(args.lr),
        "weight_decay": float(args.weight_decay), "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss", "selection": "(macro_f1 + micro_f1) / 2",
        "encoder_frozen": True, "embedding_normalized": True,
        "embedding_dim": embedding_dim,
        "decision": "task head is an E10 adaptation; no official MiniLM binary task-head configuration exists",
        "embedding_digest": digest, "text_dim_used": embedding_dim,
        "five_consistency_columns": False,
    }
    state_path = run_dir / "state.pt"

    seed_everything(int(args.seed))
    r = torch.from_numpy(review_emb).to(device=device, dtype=torch.float32)
    p = torch.from_numpy(paper_emb).to(device=device, dtype=torch.float32)
    pair_features = torch.cat((r, p, torch.abs(r - p), r * p), dim=1)
    del r, p
    input_dim = int(pair_features.shape[1])
    if input_dim != 4 * embedding_dim:
        raise ValueError("unexpected semantic pair feature dimension")
    head = TaskHead(input_dim, int(args.hidden_dim), float(args.dropout)).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    train_ids = torch.from_numpy(train_ids_np).to(device)
    val_ids = torch.from_numpy(val_ids_np).to(device)
    test_ids = torch.from_numpy(test_ids_np).to(device)
    y_train = torch.from_numpy(labels[train_ids_np]).to(device=device, dtype=torch.float32)

    state = None
    if state_path.exists():
        state = torch_load(state_path)
        if state.get("config") != run_config:
            raise ValueError("existing state config differs from this invocation")
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        state["resume_count"] = int(state.get("resume_count", 0)) + 1
        print("RESUMED", state["epochs_completed"], "best", state["best_epoch"], flush=True)
    else:
        state = {
            "schema": 1, "config": run_config, "epochs_completed": 0,
            "early_stop": False, "best_epoch": -1, "best_score": float("-inf"),
            "best_val": None, "best_head": None, "counter": 0,
            "history": [], "elapsed_seconds": 0.0, "resume_count": 0,
        }

    def evaluate(indices):
        head.eval()
        with torch.no_grad():
            return head(pair_features[indices]).detach().cpu().numpy()

    history = list(state["history"])
    completed = int(state["epochs_completed"])
    for epoch in range(completed + 1, int(args.epochs) + 1):
        if state.get("early_stop", False):
            break
        t_epoch = time.time()
        head.train()
        order = torch.randperm(len(train_ids_np), device=device)
        total_loss = 0.0
        n_seen = 0
        for start in range(0, len(train_ids_np), int(args.batch_size)):
            batch = train_ids[order[start:start + int(args.batch_size)]]
            optimizer.zero_grad()
            logits = head(pair_features[batch])
            loss = F.binary_cross_entropy_with_logits(logits, y_train[order[start:start + int(args.batch_size)]])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu().item()) * int(batch.numel())
            n_seen += int(batch.numel())

        val_logits = evaluate(val_ids)
        val = binary_metrics(labels[val_ids_np], val_logits)
        val_score = selection_score(val)
        improved = val_score > float(state["best_score"])
        if improved:
            state["best_score"] = float(val_score)
            state["best_epoch"] = int(epoch)
            state["best_val"] = val
            state["best_head"] = to_cpu(head.state_dict())
            state["counter"] = 0
        else:
            state["counter"] = int(state.get("counter", 0)) + 1
        state["epochs_completed"] = int(epoch)
        if int(args.patience) > 0 and state["counter"] >= int(args.patience):
            state["early_stop"] = True
        epoch_seconds = time.time() - t_epoch
        state["elapsed_seconds"] = float(state.get("elapsed_seconds", 0.0)) + epoch_seconds
        history.append({
            "epoch": int(epoch), "train_loss": float(total_loss / max(n_seen, 1)),
            "val_accuracy": val["accuracy"], "val_auroc": val["auroc"],
            "val_macro_f1": val["macro_f1"], "val_micro_f1": val["micro_f1"],
            "val_selection": val_score, "improved": bool(improved),
            "counter": int(state["counter"]), "epoch_seconds": round(epoch_seconds, 3),
        })
        state["history"] = history
        state["head"] = to_cpu(head.state_dict())
        state["optimizer"] = to_cpu(optimizer.state_dict())
        state["rng"] = capture_rng()
        state["wall_seconds"] = round(time.time() - t_wall, 3)
        atomic_torch_save(state, state_path)
        print(
            "EPOCH", epoch, "train_loss %.6f" % (total_loss / max(n_seen, 1)),
            "val_auroc %.4f val_macro %.4f val_micro %.4f" %
            (val["auroc"], val["macro_f1"], val["micro_f1"]),
            "best", improved, "best_epoch", state["best_epoch"], "counter", state["counter"],
            "elapsed %.1f" % (time.time() - t_wall), flush=True,
        )
        if state.get("early_stop", False):
            print("EARLY_STOP", epoch, flush=True)
            break

    if state.get("best_head") is None:
        raise RuntimeError("training finished without a validation checkpoint")
    head.load_state_dict(state["best_head"])
    test_logits_scalar = evaluate(test_ids)
    test_logits = scalar_logit_to_two(test_logits_scalar)
    test_y = labels[test_ids_np]
    test = binary_metrics(test_y, test_logits)
    save_test_predictions(
        run_dir / "test_predictions.npz", test_review_ids, test_uids, test_y, test_logits
    )
    result = {
        "method": "sbert", "method_label": run_config["method_label"],
        "implementation_type": "official sentence-transformers v6.3.0 frozen encoder + E10 task head",
        "context": context, "protocol": protocol, "seed": int(args.seed),
        "epochs_completed": int(state["epochs_completed"]),
        "early_stop": bool(state["early_stop"]),
        "best_epoch": int(state["best_epoch"]), "best_score": float(state["best_score"]),
        "best_val": state["best_val"], "test": test,
        "test_n": int(len(test_y)), "test_pos": int(test_y.sum()),
        "elapsed_seconds": float(state["elapsed_seconds"]),
        "wall_seconds": round(time.time() - t_wall, 3),
        "graph_sha256": meta.get("graph_sha256"),
        "graph_meta_sha256": sha256_file(args.meta),
        "embedding_cache": str(cache_path) if cache_path is not None else None,
        "embedding_cache_sha256": sha256_file(cache_path) if cache_path is not None and cache_path.exists() else None,
        "config": run_config, "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    finalize_run(run_dir, result, history)
    print(
        "RESULT", "seed", args.seed, "best_epoch", state["best_epoch"],
        "test_auroc %.4f test_macro %.4f" % (test["auroc"], test["macro_f1"]), flush=True
    )


if __name__ == "__main__":
    main()
