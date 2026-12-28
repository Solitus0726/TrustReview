#!/usr/bin/env python3
import csv
import hashlib
import os
import sys
from pathlib import Path

E2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E2_ROOT.parent))
import baseline_common as bc


def main():
    inputs = bc.load_inputs("validation")
    labels = {r["row_id"]: r["label"] for r in inputs}
    score_path = E2_ROOT / "scores" / "alignscore_validation.csv"
    with open(score_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [int(r["row_id"]) for r in rows]
    if sorted(ids) != sorted(labels) or len(ids) != len(set(ids)):
        raise ValueError("validation scores do not align with the fixed validation set")
    by_id = {r["row_id"]: r for r in inputs}
    for r in rows:
        if r["Paper_id"] != by_id[int(r["row_id"])]["Paper_id"]:
            raise ValueError("Paper_id mismatch")
    y = [labels[int(r["row_id"])] for r in rows]
    s = [float(r["fake_score"]) for r in rows]
    best, curve = bc.threshold_curve(y, s)
    fields = ["threshold", "tp", "fp", "fn", "tn", "macro_f1", "accuracy", "pred_fake_rate", "pred_fake_count"]
    bc.write_csv(E2_ROOT / "results" / "validation_threshold_curve.csv", fields, curve)
    m = bc.metrics_at_threshold(y, s, best["threshold"])
    lock = {
        "method": "alignscore_large",
        "score_field": "fake_score",
        "threshold": float(best["threshold"]),
        "threshold_on_raw_consistency": 1.0 - float(best["threshold"]),
        "rule": "maximize validation Macro-F1; tie: validation Accuracy; remaining tie: larger threshold",
        "candidate_rule": "midpoints of adjacent distinct validation fake scores plus one threshold beyond each end; predict fake iff fake_score >= threshold",
        "selected_validation_metrics": m,
        "n_validation": len(rows),
        "candidate_count": len(curve),
        "scores_sha256": bc.sha256_file(score_path),
        "input_manifest_sha256": bc.sha256_file(E2_ROOT / "results" / "input_manifest.json"),
        "code_commit": os.environ.get("E2_GIT_COMMIT") or os.environ.get("E1_GIT_COMMIT"),
    }
    bc.write_json(E2_ROOT / "results" / "thresholds_lock.json", lock)
    print("THRESHOLD_LOCKED", lock["threshold"], {k: round(m[k], 6) for k in ["macro_f1", "accuracy", "auroc"]}, "pred_fake_rate", round(m["pred_fake_rate"], 6), "candidates", len(curve), flush=True)


if __name__ == "__main__":
    main()
