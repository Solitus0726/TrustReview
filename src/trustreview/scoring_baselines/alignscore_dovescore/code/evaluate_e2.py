#!/usr/bin/env python3
import csv
import os
import sys
from pathlib import Path

import numpy as np

E2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E2_ROOT.parent))
import baseline_common as bc


def by_id(rows):
    return {int(r["row_id"]): r for r in rows}


def main():
    lock = bc.read_json(E2_ROOT / "results" / "thresholds_lock.json")
    t = float(lock["threshold"])
    val_inputs = bc.load_inputs("validation")
    test_inputs = bc.load_inputs("test")
    with open(E2_ROOT / "scores" / "alignscore_validation.csv", "r", encoding="utf-8", newline="") as f:
        vrows = by_id(list(csv.DictReader(f)))
    with open(E2_ROOT / "scores" / "alignscore_test.csv", "r", encoding="utf-8", newline="") as f:
        rows = sorted(list(csv.DictReader(f)), key=lambda r: int(r["row_id"]))
    if bc.sha256_file(E2_ROOT / "scores" / "alignscore_validation.csv") != lock["scores_sha256"]:
        raise ValueError("validation scores hash does not match threshold lock")
    ids = [r["row_id"] for r in rows]
    if sorted(map(int, ids)) != sorted(r["row_id"] for r in test_inputs) or len(ids) != len(set(ids)):
        raise ValueError("test scores do not align with fixed test rows")
    for r in rows:
        if r["Paper_id"] != by_id(test_inputs)[int(r["row_id"])]["Paper_id"]:
            raise ValueError("Paper_id mismatch")
    labels = [r["label"] for r in test_inputs]
    scores = [float(r["fake_score"]) for r in rows]
    raw = [float(r["raw_consistency"]) for r in rows]
    for f, b in zip(scores, raw):
        if abs((1.0 - b) - f) > 1e-12:
            raise ValueError("fake_score != 1 - raw_consistency")
    for r in rows:
        if "label" in r:
            raise ValueError("score file should not contain label")
    val_scores = [float(vrows[r["row_id"]]["fake_score"]) for r in val_inputs]
    val_labels = [r["label"] for r in val_inputs]
    vm = bc.metrics_at_threshold(val_labels, val_scores, t)
    tm = bc.metrics_at_threshold(labels, scores, t)
    pred = [1 if float(s) >= t else 0 for s in scores]
    pred_path = E2_ROOT / "results" / "test_predictions_alignscore.csv"
    bc.write_csv(pred_path, ["row_id", "label", "raw_consistency", "fake_score", "threshold", "pred"], [{"row_id": r["row_id"], "label": x["label"], "raw_consistency": r["raw_consistency"], "fake_score": r["fake_score"], "threshold": repr(t), "pred": p} for r, x, p in zip(rows, test_inputs, pred)])

    # One deterministic set of 1,000 paper-cluster resamples shared by E2, E3 and M4 differences.
    weights, papers = bc.bootstrap_weights(test_inputs)
    meta = {"seed": bc.BOOTSTRAP_SEED, "reps": bc.BOOTSTRAP_REPS, "n_test_reviews": len(test_inputs), "n_test_papers": len(papers), "paper_ids_sha256": __import__("hashlib").sha256("\n".join(papers).encode()).hexdigest(), "method": "resample 435 test papers with replacement; all reviews of a sampled paper enter its cluster; weight = occurrence count", "weights_sha256": None}
    npz_path = E2_ROOT / "results" / "bootstrap_test_weights.npz"
    np.savez_compressed(npz_path, weights=weights, paper_ids=np.asarray(papers), row_ids=np.asarray([r["row_id"] for r in test_inputs]), seed=np.asarray(bc.BOOTSTRAP_SEED), reps=np.asarray(bc.BOOTSTRAP_REPS))
    meta["weights_sha256"] = bc.sha256_file(npz_path)
    bc.write_json(E2_ROOT / "results" / "bootstrap_test_weights_meta.json", meta)

    bs = bc.bootstrap_single(labels, scores, t, weights)
    ci_rows = []
    ci = {}
    for name in ("macro_f1", "accuracy", "auroc"):
        arr = np.asarray(bs[name], dtype=np.float64)
        valid = arr[np.isfinite(arr)]
        lo, hi = np.quantile(valid, [0.025, 0.975])
        ci[name] = {"point": float(tm[name]), "ci_low": float(lo), "ci_high": float(hi), "valid_replicates": int(len(valid))}
        ci_rows.append({"method": "alignscore_large", "metric": name, **ci[name]})
    bc.write_csv(E2_ROOT / "results" / "test_metric_ci.csv", ["method", "metric", "point", "ci_low", "ci_high", "valid_replicates"], ci_rows)
    main_rows = [{"method": "AlignScore-large", "checkpoint": "yzha/AlignScore@8509e78", "metric": "Macro-F1", "estimate_ci95": f"{ci['macro_f1']['point']:.4f} [{ci['macro_f1']['ci_low']:.4f}, {ci['macro_f1']['ci_high']:.4f}]", "point": ci["macro_f1"]["point"], "ci_low": ci["macro_f1"]["ci_low"], "ci_high": ci["macro_f1"]["ci_high"]},
                 {"method": "AlignScore-large", "checkpoint": "yzha/AlignScore@8509e78", "metric": "Accuracy", "estimate_ci95": f"{ci['accuracy']['point']:.4f} [{ci['accuracy']['ci_low']:.4f}, {ci['accuracy']['ci_high']:.4f}]", "point": ci["accuracy"]["point"], "ci_low": ci["accuracy"]["ci_low"], "ci_high": ci["accuracy"]["ci_high"]},
                 {"method": "AlignScore-large", "checkpoint": "yzha/AlignScore@8509e78", "metric": "AUROC", "estimate_ci95": f"{ci['auroc']['point']:.4f} [{ci['auroc']['ci_low']:.4f}, {ci['auroc']['ci_high']:.4f}]", "point": ci["auroc"]["point"], "ci_low": ci["auroc"]["ci_low"], "ci_high": ci["auroc"]["ci_high"]}]
    bc.write_csv(E2_ROOT / "results" / "E2_main_table.csv", ["method", "checkpoint", "metric", "estimate_ci95", "point", "ci_low", "ci_high"], main_rows)
    summary = {"method": "AlignScore-large", "repo_id": "yzha/AlignScore", "revision": "8509e78d25bb914939fc585c626500c9b2944249", "evaluation_mode": "nli_sp", "threshold": t, "validation_metrics": vm, "test_metrics": tm, "test_confidence_intervals": ci, "bootstrap": meta, "n_validation": len(val_inputs), "n_test": len(test_inputs), "n_validation_windows": None, "score_range": [float(min(raw)), float(max(raw))], "threshold_lock_sha256": bc.sha256_file(E2_ROOT / "results" / "thresholds_lock.json")}
    bc.write_json(E2_ROOT / "results" / "E2_summary.json", summary)
    report = [
        '# E2 experiment results: AlignScore stage', "",
        'This file records the completed formal results of frozen AlignScore-large nli_sp. After the old API snapshot of DoveScore went offline, the project team approved switching to the official DeepSeek API `deepseek-flash` (current service version DeepSeek-V4.1-Flash-1214). DoveScore has completed official code verification, interface smoke testing, and a validation engineering pilot, recorded in `E2_dovescore_api_pilot.md`. Formal full-scale DoveScore scoring has not yet been executed, and DoveScore has not been written into the formal main table of this stage.', "",
        '| Method | validation threshold | Macro-F1 (95% interval) | Accuracy (95% interval) | AUROC (95% interval) |',
        "|---|---:|---:|---:|---:|",
        f"| AlignScore-large(nli_sp) | {t:.8f} | {ci['macro_f1']['point']:.4f} [{ci['macro_f1']['ci_low']:.4f}, {ci['macro_f1']['ci_high']:.4f}] | {ci['accuracy']['point']:.4f} [{ci['accuracy']['ci_low']:.4f}, {ci['accuracy']['ci_high']:.4f}] | {ci['auroc']['point']:.4f} [{ci['auroc']['ci_low']:.4f}, {ci['auroc']['ci_high']:.4f}] |",
        "", 'test n=2067. The interval is the percentile 95% interval from clustering by 435 papers and 1000 bootstrap resamples with replacement, fixed validation threshold. Frozen scoring is a single point estimate, with no training seed variance.', "",
        """## Validation threshold selection
""", "", f"validation n=2051, Macro-F1={vm['macro_f1']:.6f}, Accuracy={vm['accuracy']:.6f}, AUROC={vm['auroc']:.6f}, false-positive rate={vm['pred_fake_rate']:.6f}. The rule is to maximize Macro-F1, break ties by Accuracy, then choose the larger threshold. Candidate and confusion counts are in validation_threshold_curve.csv, and lock records are in thresholds_lock.json.", "",
        """## Notes
""", "", 'The M4 differences and unified m=15 Holm comparisons for this table are in the E3 summary artifacts; m=3 correction is not done separately in E2. After DoveScore recovery is complete, it will enter the formal E2 main table as another row, using an independently pre-declared new three-item family, without reusing or modifying the m=15 already locked in E3.', ""]
    (E2_ROOT / "results" / "E2_report.md").write_text("\n".join(report), encoding="utf-8", newline="\n")
    print("E2_EVAL_OK", {k: round(ci[k]["point"], 6) for k in ci}, "threshold", t, flush=True)


if __name__ == "__main__":
    main()
