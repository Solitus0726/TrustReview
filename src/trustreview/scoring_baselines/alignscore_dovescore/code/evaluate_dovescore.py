#!/usr/bin/env python3
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

E2 = Path(__file__).resolve().parents[1]
PAPER = E2.parent
REPO = PAPER.parents[1]
sys.path.insert(0, str(PAPER))
import baseline_common as bc

METRICS = ["macro_f1", "accuracy", "auroc"]
SCORES = E2 / "scores" / "dovescore"
RESULTS = E2 / "results"


def read_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def sha256(path):
    return bc.sha256_file(path)


def write_csv(path, fieldnames, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def table_row(rec):
    r = rec["result"]
    return {
        "row_id": rec["row_id"], "Paper_id": rec["Paper_id"], "source": rec["source"],
        "total_score": r["total_score"], "fake_score": 1.0 - r["total_score"],
        "event_score": r["event_score"], "order_score": r["order_score"],
        "descriptive_score": r["descriptive_score"], "n_events": len(r["events"]),
        "n_descriptives": len(r["descriptives"]),
        "n_true_events": sum(bool(x) for x in r["event_scores"]),
        "n_true_descriptives": sum(bool(x) for x in r["descriptive_scores"]),
        "requests": rec["requests"], "requests_failed": rec["requests_failed"],
        "prompt_tokens": rec["prompt_tokens"], "completion_tokens": rec["completion_tokens"],
        "elapsed_seconds": rec["elapsed_seconds"], "generated_at": rec["generated_at"],
    }


def load_checked(split, pass_name, require_all=True):
    inputs = bc.load_inputs(split)
    by_id = {x["row_id"]: x for x in inputs}
    recs = read_jsonl(SCORES / "{}_{}.jsonl".format(split, pass_name))
    ids = [x["row_id"] for x in recs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate row ids in {}".format(split))
    if not set(ids).issubset(by_id):
        raise ValueError("unknown row ids in {}".format(split))
    if require_all and set(ids) != set(by_id):
        raise ValueError("incomplete rows: {}/{}".format(len(ids), len(by_id)))
    for rec in recs:
        if rec.get("valid") is not True:
            raise ValueError("invalid record in {}".format(split))
        if rec["Paper_id"] != by_id[rec["row_id"]]["Paper_id"]:
            raise ValueError("Paper_id mismatch")
        r = rec["result"]
        for key in ("total_score", "event_score", "order_score", "descriptive_score"):
            v = float(r[key])
            if not math.isfinite(v) or not 0.0 <= v <= 1.0:
                raise ValueError("{} out of range for row {}".format(key, rec["row_id"]))
        if set(rec["returned_models"]) != {"deepseek-flash"}:
            raise ValueError("unexpected returned model")
        if rec["reasoning_content_present"]:
            raise ValueError("reasoning_content present")
    recs.sort(key=lambda x: x["row_id"])
    return inputs, by_id, recs


def write_score_csv(split, pass_name, recs):
    path = SCORES / "dovescore_{}_{}.csv".format(split, pass_name)
    rows = [table_row(x) for x in recs]
    write_csv(path, list(rows[0]), rows)
    return path


def script_metrics_structure(labels, scores, threshold, weights=None):
    if weights is None:
        return bc.metrics_at_threshold(labels, scores, threshold)
    return bc.weighted_metrics(labels, scores, threshold, weights)


def select_threshold():
    validation, by_id, recs = load_checked("validation", "primary", require_all=True)
    csv_path = write_score_csv("validation", "primary", recs)
    by_rec = {r["row_id"]: r for r in recs}
    y = [by_id[i]["label"] for i in [r["row_id"] for r in recs]]
    s = [1.0 - by_rec[r["row_id"]]["result"]["total_score"] for r in recs]
    best, curve = bc.threshold_curve(y, s)
    fallback_ids = [r["row_id"] for r in recs if r.get("sorter_fallback_used")]
    keep = np.array([r["row_id"] not in set(fallback_ids) for r in recs], dtype=bool)
    y_ex = np.asarray(y, dtype=np.int64)[keep]
    s_ex = np.asarray(s, dtype=np.float64)[keep]
    best_ex, curve_ex = bc.threshold_curve(y_ex, s_ex)
    curve_path = RESULTS / "dovescore_validation_threshold_curve.csv"
    write_csv(curve_path, list(curve[0]), curve)
    m = bc.metrics_at_threshold(y, s, best["threshold"])
    input_path = E2 / "inputs" / "e2_inputs_validation.csv"
    lock = {
        "method": "DoveScore (DeepSeek-V4.1-Flash-1214 API backend)",
        "score_field": "fake_score",
        "threshold": float(best["threshold"]),
        "threshold_on_raw_consistency": 1.0 - float(best["threshold"]),
        "rule": "maximize validation Macro-F1; tie: validation Accuracy; remaining tie: larger threshold",
        "candidate_rule": "midpoints of adjacent distinct validation fake scores plus one threshold beyond each end; predict fake iff fake_score >= threshold",
        "selected_validation_metrics": m,
        "n_validation": len(recs),
        "candidate_count": len(curve),
        "official_sorter_fallback_rows": fallback_ids,
        "official_sorter_fallback_count": len(fallback_ids),
        "fallback_sensitivity": {
            "n_excluding_fallback": int(keep.sum()),
            "metrics_at_primary_threshold_excluding_fallback": bc.metrics_at_threshold(y_ex, s_ex, best["threshold"]),
            "reselected_threshold_excluding_fallback": float(best_ex["threshold"]),
            "metrics_at_reselected_threshold_excluding_fallback": bc.metrics_at_threshold(y_ex, s_ex, best_ex["threshold"]),
            "candidate_count_excluding_fallback": len(curve_ex),
        },
        "scores_file": str(csv_path.relative_to(E2)).replace("\\", "/"),
        "scores_sha256": sha256(csv_path),
        "raw_primary_jsonl_sha256": sha256(SCORES / "validation_primary.jsonl"),
        "threshold_curve_sha256": sha256(curve_path),
        "input_sha256": sha256(input_path),
        "validation_used_for_threshold": "primary pass only",
        "model": {
            "api_base_url": "https://api.deepseek.com", "requested_model": "deepseek-flash",
            "returned_models_seen": sorted(set(m for r in recs for m in r["returned_models"])),
            "official_documented_serving_version_as_of_2026_12_16": "DeepSeek-V4.1-Flash-1214",
            "thinking": "disabled", "temperature": 0,
        },
        "analysis_code_commit": "worktree_without_E2_commit_during_run",
    }
    lock_path = RESULTS / "dovescore_thresholds_lock.json"
    lock_path.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("DOVESCORE_THRESHOLD_LOCKED", json.dumps({"threshold": lock["threshold"], "metrics": m, "candidates": len(curve)}, ensure_ascii=False))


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


def evaluate_test():
    lock = json.loads((RESULTS / "dovescore_thresholds_lock.json").read_text(encoding="utf-8"))
    if sha256(RESULTS / "dovescore_validation_threshold_curve.csv") != lock["threshold_curve_sha256"]:
        raise ValueError("threshold curve hash changed")
    t = float(lock["threshold"])
    inputs, by_id, recs = load_checked("test", "primary", require_all=True)
    csv_path = write_score_csv("test", "primary", recs)
    y = np.array([r["label"] for r in inputs], dtype=np.int64)
    row_ids = np.array([r["row_id"] for r in inputs], dtype=np.int64)
    by_rec = {r["row_id"]: r for r in recs}
    if any(r["row_id"] != i["row_id"] for r, i in zip(recs, inputs)):
        raise ValueError("test order mismatch")
    for r, i in zip(recs, inputs):
        if r["Paper_id"] != i["Paper_id"]:
            raise ValueError("Paper_id mismatch")
    s = np.array([1.0 - by_rec[int(i["row_id"])]["result"]["total_score"] for i in inputs], dtype=np.float64)
    point = bc.metrics_at_threshold(y, s, t)
    w = np.load(RESULTS / "bootstrap_test_weights.npz", allow_pickle=False)
    weights = w["weights"]
    if weights.shape != (1000, len(inputs)) or not np.array_equal(w["row_ids"], row_ids):
        raise ValueError("bootstrap weights misaligned")
    boot = bc.bootstrap_single(y, s, t, weights)
    boot_arr = {k: np.asarray(v, dtype=np.float64) for k, v in boot.items()}
    for k in METRICS:
        if not np.isfinite(boot_arr[k]).all():
            raise ValueError("nonfinite bootstrap values")
    ci = {k: [float(np.quantile(boot_arr[k], 0.025)), float(np.quantile(boot_arr[k], 0.975))] for k in METRICS}
    pred = (s >= t).astype(int)
    pred_rows = [{"row_id": int(row_ids[j]), "label": int(y[j]), "total_score": float(1.0 - s[j]), "fake_score": float(s[j]), "threshold": repr(t), "pred": int(pred[j])} for j in range(len(inputs))]
    pred_path = RESULTS / "dovescore_test_predictions.csv"
    write_csv(pred_path, list(pred_rows[0]), pred_rows)

    # Recomputed M4 endpoints from the ten archived prediction files.
    audit = json.loads((E2.parent / "E4" / "results" / "E4_reuse_audit.json").read_text(encoding="utf-8"))
    m4_seed_metrics = []
    m4_prob = []
    for seed in range(10):
        asset = audit["assets"]["M4_2t"][str(seed)]
        npz = np.load(asset["test_predictions"])
        if not np.array_equal(npz["node_id"], row_ids) or not np.array_equal(npz["label"], y):
            raise ValueError("M4 prediction alignment mismatch at seed {}".format(seed))
        prob = npz["prob"][:, 1].astype(np.float64)
        m = bc.metrics_at_threshold(y.tolist(), prob.tolist(), 0.5)
        for k in METRICS:
            if abs(float(m[k]) - float(audit["metrics"]["M4_2t"][str(seed)][k])) > 2e-6:
                raise ValueError("M4 recomputation mismatch seed {} {}: {} {}".format(seed, k, m[k], audit["metrics"]["M4_2t"][str(seed)][k]))
        m4_seed_metrics.append(m)
        m4_prob.append(prob)
    m4_mean = {k: float(np.mean([m4_seed_metrics[s][k] for s in range(10)])) for k in METRICS}
    m4_boot = {k: np.zeros_like(boot_arr[k]) for k in METRICS}
    for seed in range(10):
        bseed = bc.bootstrap_single(y, m4_prob[seed], 0.5, weights)
        for k in METRICS:
            m4_boot[k] += np.asarray(bseed[k], dtype=np.float64) / 10.0
    diffs = {k: m4_boot[k] - boot_arr[k] for k in METRICS}
    np.savez_compressed(RESULTS / "dovescore_bootstrap_values.npz", **{"dove_" + k: boot_arr[k] for k in METRICS}, **{"m4_" + k: m4_boot[k] for k in METRICS}, **{"diff_" + k: diffs[k] for k in METRICS})
    contrasts = []
    for k in METRICS:
        valid = diffs[k][np.isfinite(diffs[k])]
        npos = int(np.sum(valid > 0))
        praw = float(2.0 * min(npos, len(valid) - npos) / len(valid))
        lo, hi = [float(x) for x in np.quantile(valid, [0.025, 0.975])]
        contrasts.append({"metric": k, "m4_ten_seed_mean": m4_mean[k], "dovescore_point": float(point[k]), "delta_m4_minus_dovescore": float(m4_mean[k] - point[k]), "ci_low": lo, "ci_high": hi, "p_raw_two_sided": praw, "n_boot_valid": int(len(valid)), "n_positive": npos, "k_m4_higher_seeds": int(sum(1 for s in range(10) if m4_seed_metrics[s][k] > point[k]))})
    ph = holm([x["p_raw_two_sided"] for x in contrasts])
    for x, p in zip(contrasts, ph):
        x["p_holm_m3"] = float(p)
        x["verdict"] = verdict(x["ci_low"], x["ci_high"], p)
    write_csv(RESULTS / "dovescore_vs_M4.csv", list(contrasts[0]), contrasts)
    summary = {
        "method": "DoveScore (DeepSeek-V4.1-Flash-1214 API backend)",
        "threshold": t, "n_test": len(inputs), "test_metrics": point,
        "official_sorter_fallback_rows_test": [r["row_id"] for r in recs if r.get("sorter_fallback_used")],
        "test_ci_95": ci, "n_bootstrap_valid": int(np.isfinite(boot_arr["macro_f1"]).sum()),
        "m4_ten_seed_mean": m4_mean, "m4_seed_metrics": m4_seed_metrics,
        "contrasts_m4_minus_dovescore": contrasts,
        "family": {"size": 3, "holm_m": 3, "alpha": 0.05, "equivalence_margin": 0.01, "note": "New independent E2 confirmatory family after E3 m=15 was locked. E3 m=15 is unchanged."},
        "scores_file_sha256": sha256(csv_path), "predictions_file_sha256": sha256(pred_path),
        "threshold_lock_sha256": sha256(RESULTS / "dovescore_thresholds_lock.json"),
    }
    (RESULTS / "dovescore_evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("DOVESCORE_TEST_EVALUATED", json.dumps({"metrics": point, "ci95": ci}, ensure_ascii=False))
    print("DOVESCORE_VS_M4", json.dumps(contrasts, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["select_threshold", "evaluate_test"], required=True)
    args = ap.parse_args()
    if args.stage == "select_threshold":
        select_threshold()
    else:
        evaluate_test()


if __name__ == "__main__":
    main()
