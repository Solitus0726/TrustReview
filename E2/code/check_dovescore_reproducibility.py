#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import numpy as np

E2 = Path(__file__).resolve().parents[1]
PAPER = E2.parent
sys.path.insert(0, str(PAPER))
import baseline_common as bc

SCORES = E2 / "scores" / "dovescore"
RESULTS = E2 / "results"


def read_rows(split, pass_name):
    out = {}
    with open(SCORES / "{}_{}.jsonl".format(split, pass_name), "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("valid") is not True:
                    raise ValueError("invalid row")
                out[int(r["row_id"])] = r
    return out


def main():
    lock = json.loads((RESULTS / "dovescore_thresholds_lock.json").read_text(encoding="utf-8"))
    t = float(lock["threshold"])
    report = {}
    for split in ["validation", "test"]:
        a = read_rows(split, "primary")
        b = read_rows(split, "repeat2")
        inputs = bc.load_inputs(split)
        ids = [x["row_id"] for x in inputs]
        if set(a) != set(ids) or set(b) != set(ids):
            raise ValueError("incomplete reproducibility rows for " + split)
        y = [x["label"] for x in inputs]
        keys = ["total_score", "event_score", "order_score", "descriptive_score"]
        diffs = {k: [] for k in keys}
        for i in ids:
            for k in keys:
                diffs[k].append(float(a[i]["result"][k]) - float(b[i]["result"][k]))
        p = np.asarray([1.0 - float(a[i]["result"]["total_score"]) for i in ids])
        q = np.asarray([1.0 - float(b[i]["result"]["total_score"]) for i in ids])
        pred_a = p >= t
        pred_b = q >= t
        ma = bc.metrics_at_threshold(y, p, t)
        mb = bc.metrics_at_threshold(y, q, t)
        rec = {
            "n": len(ids),
            "max_abs_diff": {k: float(np.max(np.abs(v))) for k, v in diffs.items()},
            "n_diff_gt_1e-6_by_field": {k: int(np.sum(np.abs(v) > 1e-6)) for k, v in diffs.items()},
            "prediction_flips_at_locked_threshold": int(np.sum(pred_a != pred_b)),
            "primary_metrics": ma, "repeat2_metrics": mb,
            "metrics_equal_exact": bool(all(ma[k] == mb[k] for k in ("macro_f1", "accuracy", "auroc"))),
            "max_abs_metric_diff": float(max(abs(ma[k] - mb[k]) for k in ("macro_f1", "accuracy", "auroc"))),
        }
        report[split] = rec
    all_exact = all(
        report[s]["max_abs_diff"]["total_score"] == 0.0
        and report[s]["prediction_flips_at_locked_threshold"] == 0
        and report[s]["metrics_equal_exact"]
        for s in ["validation", "test"]
    )
    out = {
        "method": "DoveScore (DeepSeek-V4.1-Flash-1214 API backend)",
        "threshold_lock": str((RESULTS / "dovescore_thresholds_lock.json").relative_to(E2)).replace("\\", "/"),
        "threshold": t,
        "primary_pass": "primary used for threshold selection and primary reported metrics",
        "repeat2_usage": "reproducibility check only, never threshold selection or replacement of primary result",
        "n_training_seeds": 0,
        "n_eval_repeats": 2,
        "training_seed_variance_applicable": False,
        "stability_check": "exact_match" if all_exact else "differences_observed_report_and_investigate",
        "splits": report,
    }
    (RESULTS / "dovescore_reproducibility.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("DOVESCORE_REPRODUCIBILITY", json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
