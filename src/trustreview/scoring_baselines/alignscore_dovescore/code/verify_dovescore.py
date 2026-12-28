#!/usr/bin/env python3
import csv
import json
import math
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


def rows_by_id(path):
    return {int(r["row_id"]): r for r in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip())}


def close(a, b, tol=1e-12):
    return abs(float(a) - float(b)) <= tol


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def main():
    checks = []
    lock = json.loads((RESULTS / "dovescore_thresholds_lock.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS / "dovescore_evaluation_summary.json").read_text(encoding="utf-8"))
    repro = json.loads((RESULTS / "dovescore_reproducibility.json").read_text(encoding="utf-8"))
    sens = json.loads((RESULTS / "dovescore_sensitivity_summary.json").read_text(encoding="utf-8"))
    for split, expected in (("validation", 2051), ("test", 2067)):
        for p in ("primary", "repeat2"):
            rows = rows_by_id(SCORES / "{}_{}.jsonl".format(split, p))
            assert len(rows) == expected and all(r["valid"] for r in rows.values())
        checks.append(split + " four-pass completeness")
    val_inputs = bc.load_inputs("validation")
    val = rows_by_id(SCORES / "validation_primary.jsonl")
    ys = np.asarray([r["label"] for r in val_inputs], dtype=np.int64)
    ss = np.asarray([1.0 - val[r["row_id"]]["result"]["total_score"] for r in val_inputs], dtype=np.float64)
    best, curve = bc.threshold_curve(ys, ss)
    assert close(best["threshold"], lock["threshold"]) and len(curve) == lock["candidate_count"]
    vmetrics = bc.metrics_at_threshold(ys, ss, lock["threshold"])
    for k in METRICS:
        assert close(vmetrics[k], lock["selected_validation_metrics"][k])
    assert bc.sha256_file(E2 / lock["scores_file"]) == lock["scores_sha256"]
    assert bc.sha256_file(SCORES / "validation_primary.jsonl") == lock["raw_primary_jsonl_sha256"]
    assert bc.sha256_file(RESULTS / "dovescore_validation_threshold_curve.csv") == lock["threshold_curve_sha256"]
    checks.append("validation threshold recomputed and lock hashes matched")

    test_inputs = bc.load_inputs("test")
    primary = rows_by_id(SCORES / "test_primary.jsonl")
    repeat2 = rows_by_id(SCORES / "test_repeat2.jsonl")
    y = np.asarray([r["label"] for r in test_inputs], dtype=np.int64)
    s = np.asarray([1.0 - primary[r["row_id"]]["result"]["total_score"] for r in test_inputs], dtype=np.float64)
    s2 = np.asarray([1.0 - repeat2[r["row_id"]]["result"]["total_score"] for r in test_inputs], dtype=np.float64)
    tm = bc.metrics_at_threshold(y, s, lock["threshold"])
    for k in METRICS:
        assert close(tm[k], summary["test_metrics"][k])
    with open(RESULTS / "dovescore_test_predictions.csv", "r", encoding="utf-8", newline="") as f:
        pred = list(csv.DictReader(f))
    assert [int(r["row_id"]) for r in pred] == [r["row_id"] for r in test_inputs]
    assert all(int(r["label"]) == y[i] and int(r["pred"]) == int(s[i] >= lock["threshold"]) for i, r in enumerate(pred))
    checks.append("test primary metrics and predictions recomputed")
    weights = np.load(RESULTS / "bootstrap_test_weights.npz", allow_pickle=False)["weights"]
    boot = bc.bootstrap_single(y, s, lock["threshold"], weights)
    for k in METRICS:
        ci = np.quantile(boot[k], [0.025, 0.975])
        assert close(ci[0], summary["test_ci_95"][k][0]) and close(ci[1], summary["test_ci_95"][k][1])
    checks.append("test bootstrap CI recomputed with shared E2 paper-cluster weights")
    b = np.load(RESULTS / "dovescore_bootstrap_values.npz", allow_pickle=False)
    ps = [r["p_raw_two_sided"] for r in summary["contrasts_m4_minus_dovescore"]]
    ph = holm(ps)
    for r, p in zip(summary["contrasts_m4_minus_dovescore"], ph):
        k = r["metric"]
        d = b["diff_" + k]
        lo, hi = np.quantile(d, [0.025, 0.975])
        assert close(lo, r["ci_low"]) and close(hi, r["ci_high"]) and close(p, r["p_holm_m3"])
        assert int(np.sum(d > 0)) == r["n_positive"] == r["n_boot_valid"] == 1000
        assert r["verdict"] == 'M4 superior'
    checks.append("M4-minus-DoveScore three-metric m=3 family recomputed")
    rp = bc.metrics_at_threshold(y, s2, lock["threshold"])
    for k in METRICS:
        assert close(rp[k], sens["repeat2_test_metrics_at_primary_locked_threshold"][k])
        assert close(rp[k], repro["splits"]["test"]["repeat2_metrics"][k])
    checks.append("repeat2 test metrics and sensitivity summary matched")
    for split in ("validation", "test"):
        assert repro["splits"][split]["n"] == (2051 if split == "validation" else 2067)
        assert repro["n_eval_repeats"] == 2 and repro["n_training_seeds"] == 0
    checks.append("repeat2 recorded as two API evaluations, not training seeds")
    audit = {
        "passed": True, "checks": checks, "errors": [],
        "threshold": lock["threshold"], "validation_metrics": vmetrics, "test_metrics": tm,
        "repeat2_test_metrics": rp,
        "official_sorter_fallback_counts": {
            "validation_primary": int(sum(bool(r.get("sorter_fallback_used")) for r in val.values())),
            "validation_repeat2": int(sum(bool(r.get("sorter_fallback_used")) for r in rows_by_id(SCORES / "validation_repeat2.jsonl").values())),
            "test_primary": int(sum(bool(r.get("sorter_fallback_used")) for r in primary.values())),
            "test_repeat2": int(sum(bool(r.get("sorter_fallback_used")) for r in repeat2.values())),
        },
        "api_output_variation": {"validation_max_abs_fake_diff": repro["splits"]["validation"]["max_abs_diff"]["total_score"], "test_max_abs_fake_diff": repro["splits"]["test"]["max_abs_diff"]["total_score"], "validation_prediction_flips": repro["splits"]["validation"]["prediction_flips_at_locked_threshold"], "test_prediction_flips": repro["splits"]["test"]["prediction_flips_at_locked_threshold"]},
    }
    (RESULTS / "dovescore_final_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("DOVESCORE_FINAL_AUDIT_PASSED", json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
