#!/usr/bin/env python3
import csv
import os
import sys
from pathlib import Path

E3_ROOT = Path(__file__).resolve().parents[1]
PAPER_ROOT = E3_ROOT.parent
sys.path.insert(0, str(PAPER_ROOT))
import baseline_common as bc

VARIANTS = {
    "Cosine-single-window": ("cosine_single_validation.csv", "cosine_single_validation"),
    "Cosine-full": ("cosine_full_validation.csv", "cosine_full_validation"),
    "NLI-single-window": ("nli_single_validation.csv", "nli_single_validation"),
    "NLI-sentence-mean": ("nli_sentence_validation.csv", "nli_sentence_validation"),
}


def main():
    inputs = bc.load_inputs("validation")
    byid = {r["row_id"]: r for r in inputs}
    allcurve = []
    lock = {"rule": "only validation; candidate thresholds are midpoints of adjacent distinct fake scores plus one beyond each end; maximize Macro-F1; tie: Accuracy; remaining tie: larger threshold", "score_direction": "predict fake iff fake_score >= threshold", "e3_code_commit": os.environ.get("E3_GIT_COMMIT") or os.environ.get("E1_GIT_COMMIT"), "methods": {}}
    for name, (fn, slug) in VARIANTS.items():
        p = E3_ROOT / "scores" / fn
        with open(p, "r", encoding="utf-8", newline="") as f:
            rows = sorted(list(csv.DictReader(f)), key=lambda x: int(x["row_id"]))
        if [int(r["row_id"]) for r in rows] != sorted(byid):
            raise ValueError(f"row_id mismatch {name}")
        y = [byid[int(r["row_id"])]["label"] for r in rows]
        s = [float(r["fake_score"]) for r in rows]
        best, curve = bc.threshold_curve(y, s)
        for c in curve:
            allcurve.append({"method": name, **c})
        m = bc.metrics_at_threshold(y, s, best["threshold"])
        lock["methods"][name] = {"threshold": float(best["threshold"]), "validation_metrics": m, "candidate_count": len(curve), "scores_file": str(p.relative_to(PAPER_ROOT)), "scores_sha256": bc.sha256_file(p), "score_field": "fake_score"}
        print("LOCK", name, "threshold", best["threshold"], {k: round(m[k], 6) for k in ("macro_f1", "accuracy", "auroc")}, flush=True)
    # Reuse the finalized E2 AlignScore threshold, verifying that E3 reads the same E2 artifact.
    e2lock = bc.read_json(bc.E2_ROOT / "results" / "thresholds_lock.json")
    alc = bc.E2_ROOT / "scores" / "alignscore_validation.csv"
    if bc.sha256_file(alc) != e2lock["scores_sha256"]:
        raise ValueError("E2 AlignScore validation file no longer matches its lock")
    lock["methods"]["AlignScore-large"] = {"threshold": float(e2lock["threshold"]), "validation_metrics": e2lock["selected_validation_metrics"], "candidate_count": e2lock["candidate_count"], "scores_file": str(alc.relative_to(PAPER_ROOT)), "scores_sha256": bc.sha256_file(alc), "score_field": "fake_score", "reused_from": "E2/results/thresholds_lock.json", "e2_lock_sha256": bc.sha256_file(bc.E2_ROOT / "results" / "thresholds_lock.json")}
    bc.write_csv(E3_ROOT / "results" / "E3_validation_threshold_curves.csv", ["method", "threshold", "tp", "fp", "fn", "tn", "macro_f1", "accuracy", "pred_fake_rate", "pred_fake_count"], allcurve)
    lock["input_manifest_sha256"] = bc.sha256_file(E3_ROOT / "results" / "input_manifest.json")
    bc.write_json(E3_ROOT / "results" / "thresholds_lock.json", lock)
    print("E3_THRESHOLDS_LOCKED", flush=True)


if __name__ == "__main__":
    main()
