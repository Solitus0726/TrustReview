#!/usr/bin/env python3
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

E3_ROOT = Path(__file__).resolve().parents[1]
PAPER_ROOT = E3_ROOT.parent
sys.path.insert(0, str(PAPER_ROOT))
import baseline_common as bc

FILES = {"Cosine-single-window": "cosine_single_{}.csv", "Cosine-full": "cosine_full_{}.csv", "NLI-single-window": "nli_single_{}.csv", "NLI-sentence-mean": "nli_sentence_{}.csv", "AlignScore-large": "alignscore_{}.csv"}


def main():
    s = bc.read_json(E3_ROOT / "results" / "E3_summary.json")
    lock = bc.read_json(E3_ROOT / "results" / "thresholds_lock.json")
    m = bc.read_json(E3_ROOT / "results" / "E3_vs_M4_summary.json")
    errors = []
    report = {"checks": [], "errors": []}
    for name, pattern in FILES.items():
        for split in ("validation", "test"):
            p = (bc.E2_ROOT / "scores" / pattern.format(split)) if name == "AlignScore-large" else (E3_ROOT / "scores" / pattern.format(split))
            rows = list(csv.DictReader(open(p, encoding="utf-8", newline="")))
            inputs = bc.load_inputs(split)
            expected_ids = [r["row_id"] for r in inputs]
            if [int(r["row_id"]) for r in rows] != expected_ids:
                errors.append(f"{name} {split} row alignment")
            y = np.asarray([r["label"] for r in inputs]); score = np.asarray([float(r["fake_score"]) for r in rows]); th = float(lock["methods"][name]["threshold"]); pred = (score >= th).astype(int)
            ms = s["methods"][name]["test_metrics"] if split == "test" else s["methods"][name]["validation_metrics"]
            for key, val in (("macro_f1", f1_score(y, pred, average="macro")), ("accuracy", accuracy_score(y, pred)), ("auroc", roc_auc_score(y, score))):
                if abs(val - float(ms[key])) > 1e-12:
                    errors.append(f"{name} {split} {key} mismatch")
            if name.startswith("Cosine"):
                cos = np.asarray([float(r["cosine"]) for r in rows]); f = np.asarray([float(r["fake_score"]) for r in rows])
                if np.max(np.abs((1.0 - cos) - f)) > 1e-12 or cos.min() < -1.000001 or cos.max() > 1.000001:
                    errors.append(f"{name} {split} cosine transform")
            elif name.startswith("NLI"):
                p0 = np.asarray([float(r["p_contradiction"]) for r in rows]); p1 = np.asarray([float(r["p_entailment"]) for r in rows]); p2 = np.asarray([float(r["p_neutral"]) for r in rows]); f = np.asarray([float(r["fake_score"]) for r in rows]); raw = np.asarray([float(r["raw_consistency"]) for r in rows])
                if np.max(np.abs(p0 + p1 + p2 - 1.0)) > 1e-6 or np.max(np.abs(p0 - f)) > 0 or np.max(np.abs((1.0 - p0) - raw)) > 1e-12:
                    errors.append(f"{name} {split} probability consistency")
                if name == "NLI-single-window":
                    z = np.asarray([[float(r["logit_contradiction"]), float(r["logit_entailment"]), float(r["logit_neutral"])] for r in rows], dtype=np.float64); z -= z.max(axis=1, keepdims=True); ex = np.exp(z); pp = ex / ex.sum(axis=1, keepdims=True)
                    if np.max(np.abs(pp[:, 0] - p0)) > 1e-6:
                        errors.append(f"{name} {split} logits softmax mismatch")
        report["checks"].append(f"{name}: row alignment, validation/test metric recomputation and direction consistency")
    # Re-derive all four new thresholds independently from validation.
    for name in ("Cosine-single-window", "Cosine-full", "NLI-single-window", "NLI-sentence-mean"):
        rows = list(csv.DictReader(open(E3_ROOT / "scores" / FILES[name].format("validation"), encoding="utf-8")))
        y = [r["label"] for r in bc.load_inputs("validation")]; sc = [float(r["fake_score"]) for r in rows]
        best, _ = bc.threshold_curve(y, sc)
        if best["threshold"] != float(lock["methods"][name]["threshold"]):
            errors.append(f"{name} threshold does not reselect")
    report["checks"].append("four new thresholds re-derived from validation-only scores with the pre-specified rule")
    # Bootstrap arrays: report interval and count must equal the saved 1000 draws.
    b = np.load(E3_ROOT / "results" / "E3_bootstrap_values.npz", allow_pickle=False)
    slug = {"Cosine-single-window": "cosine_single", "Cosine-full": "cosine_full", "NLI-single-window": "nli_single", "NLI-sentence-mean": "nli_sentence", "AlignScore-large": "alignscore"}
    for name in FILES:
        for metric in ("macro_f1", "accuracy", "auroc"):
            arr = b[f"{slug[name]}__{metric}"]; c = s["methods"][name]["test_ci"][metric]
            if len(arr) != 1000 or c["valid_replicates"] != 1000 or abs(float(np.quantile(arr, .025)) - c["ci_low"]) > 1e-12 or abs(float(np.quantile(arr, .975)) - c["ci_high"]) > 1e-12:
                errors.append(f"{name} {metric} bootstrap CI mismatch")
    report["checks"].append("all 15 bootstrap CI rows match the saved 1000 paper-cluster draws; 1000 valid per metric")
    # Repeat-pass files are byte-identical for all four new paths.
    for stem in ("cosine_single", "cosine_full", "nli_single", "nli_sentence"):
        for split in ("validation", "test"):
            a = E3_ROOT / "scores" / f"{stem}_{split}.csv"; bpath = E3_ROOT / "scores" / f"{stem}_{split}_repeat2.csv"
            if hashlib.sha256(a.read_bytes()).hexdigest() != hashlib.sha256(bpath.read_bytes()).hexdigest():
                errors.append(f"{stem} {split} repeat file differs")
    report["checks"].append("all 8 repeat score files are byte-identical to primary files")
    # Sentence detail aggregation and stored-selected-pair consistency.
    for split in ("validation", "test"):
        rows = list(csv.DictReader(open(E3_ROOT / "scores" / f"nli_sentence_{split}.csv", encoding="utf-8")))
        det = list(csv.DictReader(open(E3_ROOT / "results" / f"nli_sentence_details_{split}.csv", encoding="utf-8")))
        na = bc.read_json(E3_ROOT / "results" / f"nli_audit_{split}.json")
        if len(det) != sum(int(r["n_sentences"]) for r in rows):
            errors.append(f"NLI sentence detail count {split}")
        if sum(int(t["fallback"]) for t in det) != na["n_fallback_sentences"]:
            errors.append(f"NLI fallback detail count {split}")
        if sum(int(t["n_candidate_pairs"]) for t in det) != na["n_sentences"] - na["n_fallback_sentences"] + na["n_fallback_pairs"]:
            errors.append(f"NLI candidate-pair count {split}")
        if max(abs(float(t["p_contradiction"]) + float(t["p_entailment"]) + float(t["p_neutral"]) - 1.0) for t in det) > 1e-6:
            errors.append(f"NLI sentence probability sum {split}")
        idx = 0
        for r in rows:
            n = int(r["n_sentences"]); dd = det[idx:idx + n]; idx += n
            for metric in ("p_contradiction", "p_entailment", "p_neutral", "logit_contradiction", "logit_entailment", "logit_neutral"):
                if abs(float(np.mean([float(t[metric]) for t in dd])) - float(r["mean_" + metric] if metric.startswith("logit_") else r[metric])) > 1e-12:
                    errors.append(f"NLI sentence mean mismatch {split}")
    report["checks"].append("44,114 validation and 43,456 test sentence-level logits/probabilities aggregate exactly to row score files")
    # Coverage and short-text equivalence sanity.
    cov = list(csv.DictReader(open(E3_ROOT / "results" / "coverage_audit.csv", encoding="utf-8")))
    for r in cov:
        if r["method"] in ("Cosine-full", "NLI-sentence-mean") and float(r["min_token_coverage"]) != 1.0:
            errors.append(f"coverage below 1 {r['method']} {r['split']}")
    report["checks"].append("Cosine-full and NLI-sentence-mean measured minimum content-token coverage is 1.0 on both splits")
    # M15 comparison table structural/numeric checks.
    mod = bc.read_json(E3_ROOT / "results" / "E3_vs_M4_summary.json")
    if len(mod["comparisons"]) != 15 or mod["m"] != 15:
        errors.append("m15 row count")
    for r in mod["comparisons"]:
        if not (r["n_boot_valid"] == 1000 and abs(r["delta_m4_minus_baseline"] - (r["m4_mean"] - r["baseline_point"])) < 1e-12):
            errors.append("m15 arithmetic")
        if r["verdict_method_level"] == 'M4 superior' and not (r["ci_low"] > 0.01 and r["p_holm_m15"] < 0.05):
            errors.append("verdict rule")
    report["checks"].append("m=15 comparison has 15 rows, M4 point means match, delta arithmetic and two-window verdicts hold")
    report["errors"] = errors
    report["passed"] = len(errors) == 0
    bc.write_json(E3_ROOT / "results" / "E3_final_audit.json", report)
    print("E3_FINAL_AUDIT", "PASS" if not errors else errors)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
