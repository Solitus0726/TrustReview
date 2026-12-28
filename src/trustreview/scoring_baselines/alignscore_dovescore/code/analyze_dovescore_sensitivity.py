#!/usr/bin/env python3
import csv
import json
import sys
from pathlib import Path

import numpy as np

E2 = Path(__file__).resolve().parents[1]
PAPER = E2.parent
sys.path.insert(0, str(PAPER))
import baseline_common as bc

RESULTS = E2 / "results"
SCORES = E2 / "scores" / "dovescore"
METRICS = ["macro_f1", "accuracy", "auroc"]


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def verdict(lo, hi, p):
    if lo > 0.01 and p < 0.05:
        return 'M4 superior'
    if hi < -0.01 and p < 0.05:
        return 'DoveScore superior'
    if lo > -0.01 and hi < 0.01:
        return 'equivalent'
    return 'Uncertain'


def read_scores(split, pass_name, wanted):
    rows = [json.loads(x) for x in (SCORES / "{}_{}.jsonl".format(split, pass_name)).read_text(encoding="utf-8").splitlines() if x.strip()]
    by_id = {int(x["row_id"]): x for x in rows}
    if set(by_id) != set(wanted) or not all(x["valid"] for x in rows):
        raise ValueError("incomplete " + split + " " + pass_name)
    return [1.0 - float(by_id[i]["result"]["total_score"]) for i in wanted]


def main():
    inputs = bc.load_inputs("test")
    ids = [x["row_id"] for x in inputs]
    y = np.asarray([x["label"] for x in inputs], dtype=np.int64)
    t = float(json.loads((RESULTS / "dovescore_thresholds_lock.json").read_text(encoding="utf-8"))["threshold"])
    weights = np.load(RESULTS / "bootstrap_test_weights.npz", allow_pickle=False)["weights"]
    summary = json.loads((RESULTS / "dovescore_evaluation_summary.json").read_text(encoding="utf-8"))
    repro = json.loads((RESULTS / "dovescore_reproducibility.json").read_text(encoding="utf-8"))
    primary = np.asarray(read_scores("test", "primary", ids), dtype=np.float64)
    repeat = np.asarray(read_scores("test", "repeat2", ids), dtype=np.float64)
    rb = {k: np.asarray(v, dtype=np.float64) for k, v in bc.bootstrap_single(y, repeat, t, weights).items()}
    rci = {k: [float(np.quantile(rb[k], 0.025)), float(np.quantile(rb[k], 0.975))] for k in METRICS}
    repeat_point = bc.metrics_at_threshold(y, repeat, t)
    # Bootstrap the M4-minus-repeat2 differences using the same M4 bootstrap arrays from primary evaluation.
    b = np.load(RESULTS / "dovescore_bootstrap_values.npz", allow_pickle=False)
    rows = []
    for k in METRICS:
        db = np.asarray(b["m4_" + k], dtype=np.float64) - rb[k]
        npos = int(np.sum(db > 0))
        p = float(2.0 * min(npos, len(db) - npos) / len(db))
        lo, hi = [float(x) for x in np.quantile(db, [0.025, 0.975])]
        rows.append({"metric": k, "m4_ten_seed_mean": summary["m4_ten_seed_mean"][k],
                     "dovescore_repeat2": float(repeat_point[k]),
                     "delta_m4_minus_dovescore_repeat2": float(summary["m4_ten_seed_mean"][k] - repeat_point[k]),
                     "ci_low": lo, "ci_high": hi, "p_raw_two_sided": p, "n_boot_valid": len(db),
                     "n_positive": npos, "k_m4_higher_seeds": int(sum(summary["m4_seed_metrics"][s][k] > repeat_point[k] for s in range(10))),
                     "p_holm_m3": None, "verdict": None})
    for r, p in zip(rows, holm([r["p_raw_two_sided"] for r in rows])):
        r["p_holm_m3"] = float(p)
        r["verdict"] = verdict(r["ci_low"], r["ci_high"], p)
    with open(RESULTS / "dovescore_vs_M4_repeat2_sensitivity.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Fallback exclusion sensitivity for the reported primary test metrics.
    fallback = set(summary.get("official_sorter_fallback_rows_test", []))
    keep = np.array([i not in fallback for i in ids], dtype=bool)
    ex_point = bc.metrics_at_threshold(y[keep], primary[keep], t)
    # Also compute fallback count and scores on validation for the report.
    out = {
        "primary_test_metrics": summary["test_metrics"],
        "primary_test_ci95": summary["test_ci_95"],
        "repeat2_test_metrics_at_primary_locked_threshold": repeat_point,
        "repeat2_test_ci95": rci,
        "repeat2_vs_M4_sensitivity_family_m3": rows,
        "official_sorter_fallback_exclusion_sensitivity_test": {
            "n_primary": len(ids), "n_excluding_fallback": int(keep.sum()),
            "excluded_row_ids": sorted(fallback),
            "metrics_at_locked_threshold_excluding_fallback": ex_point,
        },
        "validation_primary_vs_repeat2": {
            "primary": repro["splits"]["validation"]["primary_metrics"],
            "repeat2": repro["splits"]["validation"]["repeat2_metrics"],
            "prediction_flips": repro["splits"]["validation"]["prediction_flips_at_locked_threshold"],
        },
        "interpretation_guard": "repeat2 is a second API implementation run, not an independent training seed. DeepSeek API output varied at temperature 0. Primary remains the predeclared main result. Repeat2 and fallback exclusions are sensitivity checks, not replacements.",
    }
    (RESULTS / "dovescore_sensitivity_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
