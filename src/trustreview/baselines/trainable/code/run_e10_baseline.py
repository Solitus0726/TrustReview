#!/usr/bin/env python3
"""Run one E10 priority baseline on the fixed E8-B context and one seed."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from e10_four_common import DEFAULT_GRAPH_DIR, DEFAULT_RUNS_ROOT, SOURCE_REVISIONS
from e10_four_common import atomic_write_json, load_context, save_test_predictions, seed_everything
from e10_dmgi import train_dmgi
from e10_fame import FAME_CONFIG, fame_review_embedding
from e10_gnn import train_gcn_gat
from e10_probe import fit_unified_probe, save_probe_artifacts


def run_fame(ctx, run_dir: Path, seed: int) -> dict[str, Any]:
    t0 = time.time()
    config = dict(FAME_CONFIG)
    config.update({"seed": int(seed), "device": "not applicable (NumPy/SciPy)"})
    review_emb = fame_review_embedding(ctx, seed)
    np.save(run_dir / "review_embeddings.npy", np.asarray(review_emb, dtype=np.float64))
    train_idx = np.flatnonzero(ctx.review_masks["train_mask"])
    val_idx = np.flatnonzero(ctx.review_masks["val_mask"])
    test_idx = np.flatnonzero(ctx.review_masks["test_mask"])
    probe = fit_unified_probe(review_emb, ctx.review_labels, train_idx, val_idx, test_idx, seed)
    save_probe_artifacts(run_dir, probe)
    save_test_predictions(run_dir, ctx, test_idx, probe["test_logits"], probe["test_prob"], probe["test_label"])
    result = {
        "method": "fame",
        "context": ctx.meta["context"],
        "protocol": ctx.meta["protocol"],
        "seed": int(seed),
        "implementation": "E10 faithful reimplementation of FAME's training-free FastRP core with fixed equal weights; no official label-tuned Optuna",
        "source": SOURCE_REVISIONS["fame"],
        "config": config,
        "probe": {
            "selected_C": float(probe["selected_C"]),
            "candidates": probe["candidates"],
            "classification_rule": probe["classification_rule"],
            "feature_scaling": "training-review standardization, fitted before C selection",
        },
        "val": probe["val"],
        "test": probe["test"],
        "test_n": int(len(probe["test_label"])),
        "test_pos": int(probe["test_label"].sum()),
        "graph_sha256": ctx.graph_sha256,
        "graph_meta_sha256": ctx.meta_sha256,
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    atomic_write_json(run_dir / "result.json", result)
    return result


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", required=True, choices=["fame", "dmgi", "gcn", "gat"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--graph-dir", default=str(DEFAULT_GRAPH_DIR), help="E8 fixed/B graph directory containing graph.bin and meta.json")
    ap.add_argument("--context", default="fixed")
    ap.add_argument("--protocol", default="B")
    ap.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda:0, ...; use the same setting for all seeds of a method")
    ap.add_argument("--max-epochs", type=int, default=None, help="debug override only; formal priority runs keep the per-method default")
    ap.add_argument("--patience", type=int, default=None, help="debug override only; formal priority runs keep the per-method default")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.seed not in (0, 1, 2, 3, 4):
        raise SystemExit("E10 priority seeds are exactly 0..4")
    run_dir = Path(args.runs_root) / args.method / args.context / args.protocol / ("seed" + str(args.seed))
    if (run_dir / "complete.json").exists() and (run_dir / "result.json").exists():
        print("ALREADY_COMPLETE", run_dir, flush=True)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(int(args.seed))
    ctx = load_context(Path(args.graph_dir), args.context, args.protocol)
    atomic_write_json(run_dir / "input_binding.json", {
        "method": args.method,
        "seed": int(args.seed),
        "graph_dir": str(Path(args.graph_dir).resolve()),
        "graph_sha256": ctx.graph_sha256,
        "graph_meta_sha256": ctx.meta_sha256,
        "source_commit": SOURCE_REVISIONS[args.method]["commit"],
    })
    if args.method == "fame":
        result = run_fame(ctx, run_dir, int(args.seed))
    elif args.method == "dmgi":
        result = train_dmgi(ctx, run_dir, int(args.seed), args.device, args.max_epochs, args.patience)
    else:
        result = train_gcn_gat(ctx, run_dir, args.method, int(args.seed), args.device, args.max_epochs, args.patience)
    atomic_write_json(run_dir / "complete.json", {
        "complete": True,
        "method": args.method,
        "context": args.context,
        "protocol": args.protocol,
        "seed": int(args.seed),
        "result": str(run_dir / "result.json"),
    })
    keep = ("seed", "epochs_completed", "early_stop", "best_epoch", "test", "elapsed_seconds")
    print("RESULT", args.method, {k: result[k] for k in keep if k in result}, flush=True)


if __name__ == "__main__":
    main()
