#!/usr/bin/env python3
import csv
import sys
from pathlib import Path

import numpy as np

E2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E2_ROOT.parent))
import baseline_common as bc


def read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return sorted(list(csv.DictReader(f)), key=lambda r: int(r["row_id"]))


def main():
    lock = bc.read_json(E2_ROOT / "results" / "thresholds_lock.json")
    t = float(lock["threshold"])
    out = {}
    for split in ("validation", "test"):
        a = read_csv(E2_ROOT / "scores" / f"alignscore_{split}.csv")
        b = read_csv(E2_ROOT / "scores" / f"alignscore_{split}_repeat2.csv")
        if [r["row_id"] for r in a] != [r["row_id"] for r in b]:
            raise ValueError("repeat row ids differ")
        labels = [r["label"] for r in bc.load_inputs(split)]
        ra = np.asarray([float(r["fake_score"]) for r in a]); rb = np.asarray([float(r["fake_score"]) for r in b])
        raw_a = np.asarray([float(r["raw_consistency"]) for r in a]); raw_b = np.asarray([float(r["raw_consistency"]) for r in b])
        pa = (ra >= t).astype(int); pb = (rb >= t).astype(int)
        ma = bc.metrics_at_threshold(labels, ra, t); mb = bc.metrics_at_threshold(labels, rb, t)
        out[split] = {
            "n": len(a),
            "max_abs_raw_diff": float(np.max(np.abs(raw_a - raw_b))),
            "max_abs_fake_score_diff": float(np.max(np.abs(ra - rb))),
            "n_fake_score_diff_gt_1e-6": int(np.sum(np.abs(ra - rb) > 1e-6)),
            "prediction_flips_at_locked_threshold": int(np.sum(pa != pb)),
            "metrics_first": {k: float(ma[k]) for k in ("macro_f1", "accuracy", "auroc")},
            "metrics_repeat2": {k: float(mb[k]) for k in ("macro_f1", "accuracy", "auroc")},
            "all_metrics_equal": all(abs(ma[k] - mb[k]) <= 1e-15 for k in ("macro_f1", "accuracy", "auroc")),
        }
    bc.write_json(E2_ROOT / "results" / "reproducibility_alignscore.json", out)
    print("REPRODUCIBILITY_OK", out, flush=True)


if __name__ == "__main__":
    main()
