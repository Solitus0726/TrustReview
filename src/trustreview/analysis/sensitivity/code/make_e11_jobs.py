#!/usr/bin/env python3
# Build E11 queues for the priority, deferred, or full 85-run plan.

import argparse
import json
from pathlib import Path


HIDDEN = [32, 96, 128, 150, 200, 256]
LEARNING_RATES = ["0.001", "0.002", "0.003", "0.004", "0.006", "0.007", "0.008", "0.009", "0.01"]
POST_HIDDEN = {32, 128}
POST_LR = {"0.002", "0.004", "0.008", "0.009"}
SEEDS = [0, 1, 2, 3, 4]
RATIOS = ["60_20_20", "80_10_10"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e11-root", default="/workspace/trustreview/src/trustreview/analysis/sensitivity")
    ap.add_argument("--e8-root", default="/workspace/trustreview/src/trustreview/training/reviewcritique")
    ap.add_argument("--scope", choices=["priority", "deferred", "full"], default="priority")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.e11_root)
    e8 = Path(args.e8_root)
    jobs = []
    for h in HIDDEN:
        for seed in SEEDS:
            if (h in POST_HIDDEN) != (args.scope == "deferred") and args.scope != "full":
                continue
            rod = root / "runs" / "hidden" / f"h{h}" / f"seed{seed}"
            jobs.append({
                "job_id": f"hidden_h{h}_seed{seed}", "axis": "hidden_dimension",
                "value": str(h), "hidden_dim": h, "lr": 0.005, "seed": seed,
                "data_prefix": str(e8 / "data" / "graphs" / "fixed"), "dataset": "B", "out_dir": str(rod),
            })
    for lr in LEARNING_RATES:
        for seed in SEEDS:
            if (lr in POST_LR) != (args.scope == "deferred") and args.scope != "full":
                continue
            slug = lr.replace(".", "p")
            rod = root / "runs" / "lr" / f"lr_{slug}" / f"seed{seed}"
            jobs.append({
                "job_id": f"lr_{slug}_seed{seed}", "axis": "learning_rate",
                "value": lr, "hidden_dim": 64, "lr": float(lr), "seed": seed,
                "data_prefix": str(e8 / "data" / "graphs" / "fixed"), "dataset": "B", "out_dir": str(rod),
            })
    for ratio in RATIOS:
        if args.scope == "deferred":
            continue
        for seed in SEEDS:
            rod = root / "runs" / "ratio" / f"ratio_{ratio}" / f"seed{seed}"
            jobs.append({
                "job_id": f"ratio_{ratio}_seed{seed}", "axis": "training_set_ratio",
                "value": ratio, "hidden_dim": 64, "lr": 0.005, "seed": seed,
                "data_prefix": str(root / f"ratio_{ratio}" / "data" / "graphs" / "fixed"),
                "dataset": "B", "out_dir": str(rod),
            })
    expected = {"priority": 55, "deferred": 30, "full": 85}[args.scope]
    assert len(jobs) == expected, (len(jobs), args.scope)
    assert len({j["job_id"] for j in jobs}) == expected
    out = Path(args.out) if args.out else root / "queue" / f"e11_{args.scope}_jobs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jobs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E11_JOBS", args.scope, len(jobs), out)
    for j in jobs[:1] + jobs[-1:]:
        print(j)


if __name__ == "__main__":
    main()
