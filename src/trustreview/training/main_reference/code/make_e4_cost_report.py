#!/usr/bin/env python
"""Create descriptive cost/capacity table for the ten new E4 runs."""

import csv
import json
import re
from pathlib import Path

E4 = Path(__file__).resolve().parents[1]

SETS = [
    ("M4|3t", "e4_m4_3t", "m4_3t_s{}.log"),
    ("M4|2t+writes", "e4_m4_2t_writes", "m4_2t_writes_s{}.log"),
]
VAL = re.compile(rb"Epoch\s+(\d+) \| Val_Acc ([0-9.]+) \| Val_AUROC ([0-9.]+) \| Macro-F1 ([0-9.]+) \| Micro-F1 ([0-9.]+)")
TEST_TQDM = re.compile(rb"17/17 \[([0-9]+):([0-9]{2})<")


def main():
    stats = json.loads((E4 / "results/E4_checkpoint_stats.json").read_text(encoding="utf-8"))["checkpoints"]
    by_tail = {Path(x["path"]).as_posix().split('paper_revision/E4/')[-1]: x for x in stats if "runs/prod/" in x["path"].replace("\\", "/")}
    rows = []
    for group, dataset, logpat in SETS:
        for seed in range(5):
            d = E4 / "runs/prod" / dataset / ("seed_{}".format(seed))
            log = (E4 / "logs/train" / logpat.format(seed)).read_bytes()
            vals = [(int(a), float(d), float(e)) for a, b, c, d, e in VAL.findall(log)]
            best = float("-inf")
            best_epoch = None
            bad = 0
            for epoch, macro, micro in vals:
                score = (macro + micro) / 2.0
                if score < best:
                    bad += 1
                else:
                    best = score
                    best_epoch = epoch
                    bad = 0
            assert bad <= 50, (group, seed, bad)
            assert log.count(b"Saving model") >= 1
            assert b"Early stopping!" in log
            before = log[:log.rfind(b"Testing Evaluation Metrics")]
            hit = TEST_TQDM.findall(before)[-1]
            test_seconds = int(hit[0]) * 60 + int(hit[1])
            res = dict(line.split(": ", 1) for line in (d / "result.txt").read_text(encoding="utf-8").splitlines() if ": " in line)
            ck = by_tail["runs/prod/{}/seed_{}/checkpoint.pt".format(dataset, seed)]
            row = {
                "group": group, "dataset": dataset, "seed": seed,
                "n_params": ck["n_params"], "checkpoint_bytes": ck["file_bytes"],
                "best_epoch_zero_based": best_epoch, "best_val_score": best, "epochs_ran": int(res["Epochs"]),
                "wall_seconds": float(res["WallSeconds"]),
                "avg_wall_seconds_per_epoch": float(res["WallSeconds"]) / int(res["Epochs"]),
                "test_forward_seconds_from_tqdm": test_seconds,
            }
            rows.append(row)
    out = E4 / "results/E4_cost_report.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for group, _, _ in SETS:
        rr = [x for x in rows if x["group"] == group]
        summary[group] = {k: sum(float(x[k]) for x in rr) / len(rr) for k in
                          ("n_params", "checkpoint_bytes", "epochs_ran", "wall_seconds",
                           "avg_wall_seconds_per_epoch", "test_forward_seconds_from_tqdm")}
        summary[group]["wall_seconds_total"] = sum(float(x["wall_seconds"]) for x in rr)
    (E4 / "results/E4_cost_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(r)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
