#!/usr/bin/env python3
# Frozen AlignScore-large scoring with the official nli_sp implementation.
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

E2_ROOT = Path(__file__).resolve().parents[1]
PAPER_ROOT = E2_ROOT.parent
os.environ.setdefault("HF_HOME", str(E2_ROOT.parents[2] / "hf_cache"))
sys.path.insert(0, str(PAPER_ROOT))
import baseline_common as bc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(E2_ROOT / "configs" / "alignscore_large.json"))
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--block", type=int, default=25)
    ap.add_argument("--tag", default="", help="optional suffix for a repeat pass")
    args = ap.parse_args()
    cfg = bc.read_json(args.config)
    checkpoint = E2_ROOT / cfg["checkpoint_relpath"]
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if checkpoint.stat().st_size != int(cfg["checkpoint_bytes"]):
        raise ValueError("checkpoint size mismatch")
    ckpt_sha = bc.sha256_file(checkpoint)
    if ckpt_sha != cfg["checkpoint_sha256"]:
        raise ValueError("checkpoint SHA256 mismatch")
    manifest = bc.read_json(E2_ROOT / "results" / "input_manifest.json")
    inputs = bc.load_inputs(args.split)
    expected_hash = manifest["splits"][args.split]["canonical_content_sha256"]
    cur_hash = hashlib.sha256()
    for r in inputs:
        cur_hash.update((str(r["row_id"]) + "\t" + r["Paper_id"] + "\t" + str(r["label"]) + "\t" + r["paper_text"] + "\t" + r["review_text"] + "\n").encode("utf-8"))
    if cur_hash.hexdigest() != expected_hash:
        raise ValueError("canonical input hash mismatch")

    scores_dir = E2_ROOT / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    final_path = scores_dir / f"alignscore_{args.split}{args.tag}.csv"
    partial_path = scores_dir / f"alignscore_{args.split}{args.tag}.partial.csv"
    fields = ["row_id", "Paper_id", "split", "raw_consistency", "fake_score"]
    if final_path.exists():
        print("ALIGNSCORE_ALREADY_COMPLETE", final_path, flush=True)
        return
    existing = {}
    if partial_path.exists():
        with open(partial_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                existing[int(r["row_id"])] = r
    missing = [r for r in inputs if int(r["row_id"]) not in existing]
    if not partial_path.exists():
        bc.write_csv(partial_path, fields, [])
    print(f"input {args.split} n={len(inputs)} existing={len(existing)} missing={len(missing)}", flush=True)
    if missing:
        sys.path.insert(0, str(E2_ROOT / "third_party" / "AlignScore" / "src"))
        import torch
        import transformers
        if not hasattr(transformers, "AdamW"):
            # transformers removed this alias in 4.50; the AlignScore import uses it only for training optimizers.
            transformers.AdamW = torch.optim.AdamW
        from alignscore import AlignScore
        torch.manual_seed(0)
        t0 = time.time()
        scorer = AlignScore(
            model=cfg["backbone"],
            batch_size=int(cfg["batch_size"]),
            device=cfg["device"],
            ckpt_path=str(checkpoint),
            evaluation_mode=cfg["evaluation_mode"],
            verbose=False,
        )
        print(f"loaded_alignscore seconds={time.time()-t0:.1f}", flush=True)
        for start in range(0, len(missing), args.block):
            block = missing[start:start + args.block]
            contexts = [r["paper_text"] for r in block]
            claims = [r["review_text"] for r in block]
            vals = scorer.score(contexts=contexts, claims=claims)
            if len(vals) != len(block):
                raise ValueError("AlignScore returned wrong number of values")
            new_rows = []
            for r, v in zip(block, vals):
                v = float(v)
                if not math.isfinite(v) or v < -1e-6 or v > 1.0 + 1e-6:
                    raise ValueError(f"invalid AlignScore raw score row={r['row_id']}: {v}")
                new_rows.append({"row_id": r["row_id"], "Paper_id": r["Paper_id"], "split": args.split, "raw_consistency": repr(v), "fake_score": repr(1.0 - v)})
            with open(partial_path, "a", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerows(new_rows)
                f.flush()
            print(f"alignscore {args.split} rows={min(start+len(block),len(missing))}/{len(missing)} elapsed={time.time()-t0:.1f}s", flush=True)
    with open(partial_path, "r", encoding="utf-8", newline="") as f:
        got = {int(r["row_id"]): r for r in csv.DictReader(f)}
    rows = []
    for r in inputs:
        if int(r["row_id"]) not in got:
            raise ValueError(f"missing score row {r['row_id']}")
        rows.append(got[int(r["row_id"])])
    bc.write_csv(final_path, fields, rows)
    partial_path.unlink()
    provenance = {
        "method": cfg["method"],
        "repo_id": cfg["repo_id"],
        "revision": cfg["revision"],
        "checkpoint_file": cfg["checkpoint_file"],
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "upstream_git_commit": cfg["upstream_git_commit"],
        "upstream_package_version": cfg["upstream_package_version"],
        "evaluation_mode": cfg["evaluation_mode"],
        "backbone": cfg["backbone"],
        "batch_size": cfg["batch_size"],
        "split": args.split,
        "n": len(rows),
        "input_manifest_path": str(E2_ROOT / "results" / "input_manifest.json"),
        "input_manifest_sha256": bc.sha256_file(E2_ROOT / "results" / "input_manifest.json"),
        "scores_file": str(final_path),
        "scores_sha256": bc.sha256_file(final_path),
        "code_commit": os.environ.get("E2_GIT_COMMIT") or os.environ.get("E1_GIT_COMMIT"),
        "command": " ".join(sys.argv),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "pytorch_lightning": md.version("pytorch_lightning"),
        "nltk": md.version("nltk"),
        "spacy": md.version("spacy"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "compatibility_shim": "transformers.AdamW -> torch.optim.AdamW before importing official AlignScore source; only an unused training optimizer alias",
        "source_dir": str(E2_ROOT / "third_party" / "AlignScore"),
        "source_inference_py_sha256": bc.sha256_file(E2_ROOT / "third_party" / "AlignScore" / "src" / "alignscore" / "inference.py"),
        "upstream_source_inference_py_sha256": cfg["compatibility_patch"]["upstream_sha256"],
        "compatibility_patch": cfg["compatibility_patch"],
        "source_model_py_sha256": bc.sha256_file(E2_ROOT / "third_party" / "AlignScore" / "src" / "alignscore" / "model.py"),
    }
    bc.write_json(E2_ROOT / "results" / f"provenance_alignscore_{args.split}{args.tag}.json", provenance)
    print("ALIGNSCORE_SCORE_OK", args.split, len(rows), "raw_range", min(float(r["raw_consistency"]) for r in rows), max(float(r["raw_consistency"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
