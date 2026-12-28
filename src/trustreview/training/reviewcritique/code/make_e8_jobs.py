#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/trustreview/src/trustreview/training/reviewcritique/queue/jobs.json")
    args = ap.parse_args()
    root = Path("/workspace/trustreview/src/trustreview/training/reviewcritique")
    jobs = []

    def add(kind, context_key, protocol, seed, data_prefix, run_prefix):
        jobs.append({
            "job_id": f"{kind}/{context_key}/{protocol}/seed{seed}",
            "kind": kind, "context": context_key, "protocol": protocol, "seed": seed,
            "data_prefix": data_prefix, "dataset": protocol,
            "run_dir": str(Path(run_prefix) / protocol / f"seed{seed}"),
            "n_epochs": 500,
        })

    # Main M4: fixed primary B then fixed A, then all five folds.
    for protocol in ("B", "A"):
        for seed in range(5):
            add("main_fixed", "fixed", protocol, seed,
                str(root / "data" / "graphs" / "fixed"), str(root / "runs" / "main" / "fixed"))
    for fold in range(5):
        for protocol in ("B", "A"):
            for seed in range(5):
                add("main_cv", f"fold{fold}", protocol, seed,
                    str(root / "data" / "graphs" / f"fold{fold}"), str(root / "runs" / "main" / f"fold{fold}"))
    # D7 target-only auxiliary control on the fixed split.
    for protocol in ("B", "A"):
        for seed in range(5):
            add("target_only", "fixed", protocol, seed,
                str(root / "data" / "target_only" / "fixed"), str(root / "runs" / "target_only" / "fixed"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema": 1, "jobs": jobs}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", len(jobs), "jobs to", out)
    print("kinds", {k: sum(1 for j in jobs if j["kind"] == k) for k in sorted(set(j["kind"] for j in jobs))})


if __name__ == "__main__":
    main()
