#!/usr/bin/env python3
# Build the original-review E11 full 85-run queue.
import argparse
import json
from pathlib import Path


HIDDEN = [32, 96, 128, 150, 200, 256]
LEARNING_RATES = ["0.001", "0.002", "0.003", "0.004", "0.006", "0.007", "0.008", "0.009", "0.01"]
RATIOS = ["60_20_20", "80_10_10"]
SEEDS = [0, 1, 2, 3, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original-root", default="/workspace/trustreview/src/trustreview/analysis/sensitivity/original")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.original_root)
    graphs = root / "data" / "graphs"
    fixed_prefix = str(graphs / "ratio_70_15_15")
    jobs = []
    for h in HIDDEN:
        for seed in SEEDS:
            jobs.append({
                "job_id": f"orig_hidden_h{h}_seed{seed}", "axis": "hidden_dimension",
                "value": str(h), "hidden_dim": h, "lr": 0.005, "seed": seed,
                "data_prefix": fixed_prefix, "dataset": "original",
                "out_dir": str(root / "runs" / "hidden" / f"h{h}" / f"seed{seed}"),
            })
    for lr in LEARNING_RATES:
        for seed in SEEDS:
            slug = lr.replace(".", "p")
            jobs.append({
                "job_id": f"orig_lr_{slug}_seed{seed}", "axis": "learning_rate",
                "value": lr, "hidden_dim": 64, "lr": float(lr), "seed": seed,
                "data_prefix": fixed_prefix, "dataset": "original",
                "out_dir": str(root / "runs" / "lr" / f"lr_{slug}" / f"seed{seed}"),
            })
    for ratio in RATIOS:
        for seed in SEEDS:
            jobs.append({
                "job_id": f"orig_ratio_{ratio}_seed{seed}", "axis": "training_set_ratio",
                "value": ratio, "hidden_dim": 64, "lr": 0.005, "seed": seed,
                "data_prefix": str(graphs / f"ratio_{ratio}"), "dataset": "original",
                "out_dir": str(root / "runs" / "ratio" / f"ratio_{ratio}" / f"seed{seed}"),
            })
    assert len(jobs) == 85 and len({j["job_id"] for j in jobs}) == 85
    assert sum(j["axis"] == "hidden_dimension" for j in jobs) == 30
    assert sum(j["axis"] == "learning_rate" for j in jobs) == 45
    assert sum(j["axis"] == "training_set_ratio" for j in jobs) == 10
    out = Path(args.out) if args.out else root / "queue" / "e11_original_jobs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jobs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E11_ORIGINAL_JOBS", len(jobs), out)


if __name__ == "__main__":
    main()
