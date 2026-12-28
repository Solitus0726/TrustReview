#!/usr/bin/env python3
import csv
import os
import sys
from pathlib import Path

import numpy as np

E3_ROOT = Path(__file__).resolve().parents[1]
PAPER_ROOT = E3_ROOT.parent
sys.path.insert(0, str(PAPER_ROOT))
import baseline_common as bc

ORDER = ["Cosine-full", "NLI-sentence-mean", "AlignScore-large", "Cosine-single-window", "NLI-single-window"]
SPEC = {
    "Cosine-single-window": {"family": "cosine", "role": 'Official default reference', "checkpoint": "sentence-transformers/all-MiniLM-L6-v2@1110a24", "scores": "E3/scores/cosine_single_{split}.csv"},
    "Cosine-full": {"family": "cosine", "role": 'Main protocol', "checkpoint": "sentence-transformers/all-MiniLM-L6-v2@1110a24", "scores": "E3/scores/cosine_full_{split}.csv"},
    "NLI-single-window": {"family": "nli", "role": 'Official default reference', "checkpoint": "cross-encoder/nli-deberta-v3-base@6c749ce", "scores": "E3/scores/nli_single_{split}.csv"},
    "NLI-sentence-mean": {"family": "nli", "role": 'Main protocol', "checkpoint": "cross-encoder/nli-deberta-v3-base@6c749ce", "scores": "E3/scores/nli_sentence_{split}.csv"},
    "AlignScore-large": {"family": "alignscore", "role": 'Main protocol', "checkpoint": "yzha/AlignScore@8509e78", "scores": "E2/scores/alignscore_{split}.csv"},
}
METRICS = ["macro_f1", "accuracy", "auroc"]


def load_scores(name, split, inputs):
    path = PAPER_ROOT / SPEC[name]["scores"].format(split=split)
    with open(path, "r", encoding="utf-8", newline="") as f:
        raw = sorted(list(csv.DictReader(f)), key=lambda r: int(r["row_id"]))
    if [int(r["row_id"]) for r in raw] != [r["row_id"] for r in inputs]:
        raise ValueError(f"row_id mismatch {name} {split}")
    if any(r["Paper_id"] != x["Paper_id"] for r, x in zip(raw, inputs)):
        raise ValueError(f"Paper_id mismatch {name} {split}")
    s = np.asarray([float(r["fake_score"]) for r in raw], dtype=np.float64)
    if not np.all(np.isfinite(s)):
        raise ValueError("nonfinite score")
    return s, path


def main():
    lock = bc.read_json(E3_ROOT / "results" / "thresholds_lock.json")
    val_inputs = bc.load_inputs("validation")
    test_inputs = bc.load_inputs("test")
    labels_v = np.asarray([r["label"] for r in val_inputs], dtype=np.int64)
    labels_t = np.asarray([r["label"] for r in test_inputs], dtype=np.int64)
    bwz = np.load(bc.E2_ROOT / "results" / "bootstrap_test_weights.npz", allow_pickle=False)
    weights = bwz["weights"].astype(np.int64)
    if weights.shape != (bc.BOOTSTRAP_REPS, len(test_inputs)):
        raise ValueError("bootstrap weight shape mismatch")
    if list(bwz["row_ids"]) != [r["row_id"] for r in test_inputs]:
        raise ValueError("bootstrap row order mismatch")
    bmeta = bc.read_json(bc.E2_ROOT / "results" / "bootstrap_test_weights_meta.json")
    if bmeta["seed"] != bc.BOOTSTRAP_SEED or bmeta["reps"] != bc.BOOTSTRAP_REPS:
        raise ValueError("bootstrap meta mismatch")
    e2lock = bc.read_json(bc.E2_ROOT / "results" / "thresholds_lock.json")
    e2summary = bc.read_json(bc.E2_ROOT / "results" / "E2_summary.json")
    summary = {"methods": {}, "bootstrap": {"seed": bc.BOOTSTRAP_SEED, "reps": bc.BOOTSTRAP_REPS, "n_test_papers": int(bmeta["n_test_papers"]), "weights_file": "E2/results/bootstrap_test_weights.npz", "weights_sha256": bmeta["weights_sha256"]}, "alpha": 0.05, "equivalence_margin": 0.01, "code_commit": os.environ.get("E3_GIT_COMMIT") or os.environ.get("E1_GIT_COMMIT")}
    all_ci_rows = []
    wide = []
    boot_saved = {}
    slug = {"Cosine-full": "cosine_full", "NLI-sentence-mean": "nli_sentence", "AlignScore-large": "alignscore", "Cosine-single-window": "cosine_single", "NLI-single-window": "nli_single"}
    for name in ORDER:
        t = float(lock["methods"][name]["threshold"])
        sv, pv = load_scores(name, "validation", val_inputs)
        st, pt = load_scores(name, "test", test_inputs)
        if bc.sha256_file(pv) != lock["methods"][name]["scores_sha256"]:
            raise ValueError(f"score file hash does not match threshold lock: {name}")
        vm = bc.metrics_at_threshold(labels_v, sv, t)
        tm = bc.metrics_at_threshold(labels_t, st, t)
        bs = bc.bootstrap_single(labels_t, st, t, weights)
        for metric in METRICS:
            boot_saved[f"{slug[name]}__{metric}"] = np.asarray(bs[metric], dtype=np.float64)
        cis = {}
        for metric in METRICS:
            arr = np.asarray(bs[metric], dtype=np.float64)
            valid = arr[np.isfinite(arr)]
            lo, hi = np.quantile(valid, [0.025, 0.975])
            cis[metric] = {"point": float(tm[metric]), "ci_low": float(lo), "ci_high": float(hi), "valid_replicates": int(len(valid))}
            all_ci_rows.append({"method": name, "metric": metric, "point": float(tm[metric]), "ci_low": float(lo), "ci_high": float(hi), "valid_replicates": int(len(valid))})
        summary["methods"][name] = {"family": SPEC[name]["family"], "role": SPEC[name]["role"], "checkpoint": SPEC[name]["checkpoint"], "threshold": t, "validation_metrics": vm, "test_metrics": tm, "test_ci": cis, "scores_sha256": bc.sha256_file(pt), "test_scores_file": str(pt.relative_to(PAPER_ROOT))}
        wide.append({"method": name, "role": SPEC[name]["role"], "checkpoint": SPEC[name]["checkpoint"], "validation_threshold": repr(t), "macro_f1": tm["macro_f1"], "macro_f1_ci_low": cis["macro_f1"]["ci_low"], "macro_f1_ci_high": cis["macro_f1"]["ci_high"], "accuracy": tm["accuracy"], "accuracy_ci_low": cis["accuracy"]["ci_low"], "accuracy_ci_high": cis["accuracy"]["ci_high"], "auroc": tm["auroc"], "auroc_ci_low": cis["auroc"]["ci_low"], "auroc_ci_high": cis["auroc"]["ci_high"], "test_n": len(test_inputs)})
        print("E3_METRIC", name, {k: round(tm[k], 6) for k in METRICS}, {k: [round(cis[k]["ci_low"], 6), round(cis[k]["ci_high"], 6)] for k in METRICS}, flush=True)
        if name == "AlignScore-large":
            # The AlignScore row must be identical to E2's stored test result and interval.
            for k in METRICS:
                if abs(tm[k] - e2summary["test_metrics"][k]) > 1e-12 or abs(cis[k]["ci_low"] - e2summary["test_confidence_intervals"][k]["ci_low"]) > 1e-12 or abs(cis[k]["ci_high"] - e2summary["test_confidence_intervals"][k]["ci_high"]) > 1e-12:
                    raise ValueError("AlignScore reuse mismatch against E2 summary")
            reuse = {"source": "E2/results/E2_summary.json", "e2_threshold_lock": "E2/results/thresholds_lock.json", "threshold": t, "e2_threshold_lock_sha256": bc.sha256_file(bc.E2_ROOT / "results" / "thresholds_lock.json"), "e2_validation_scores_sha256": bc.sha256_file(bc.E2_ROOT / "scores" / "alignscore_validation.csv"), "e2_test_scores_sha256": bc.sha256_file(bc.E2_ROOT / "scores" / "alignscore_test.csv"), "e2_summary_sha256": bc.sha256_file(bc.E2_ROOT / "results" / "E2_summary.json"), "e3_recomputed_test_metrics": tm, "e2_stored_test_metrics": e2summary["test_metrics"], "identical_to_e2": True, "not_reinferred": True}
            bc.write_json(E3_ROOT / "results" / "alignscore_reuse_manifest.json", reuse)
    bc.write_csv(E3_ROOT / "results" / "E3_main_table.csv", ["method", "role", "checkpoint", "validation_threshold", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "accuracy", "accuracy_ci_low", "accuracy_ci_high", "auroc", "auroc_ci_low", "auroc_ci_high", "test_n"], wide)
    bc.write_csv(E3_ROOT / "results" / "E3_metric_ci.csv", ["method", "metric", "point", "ci_low", "ci_high", "valid_replicates"], all_ci_rows)
    np.savez_compressed(E3_ROOT / "results" / "E3_bootstrap_values.npz", **boot_saved)
    bc.write_json(E3_ROOT / "results" / "E3_summary.json", summary)
    lines = ['# E3 experiment results', "", 'This table is a frozen simple paper-aware baseline. The full-text coverage versions of Cosine and NLI are the predefined simple-aggregation main protocol, with the official single-window as reference. AlignScore directly reuses E2. All values come from fixed thresholds and continuous fake_score, with no classifier training.', "", '| Method | Positioning | validation threshold | Macro-F1 (95% interval) | Accuracy (95% interval) | AUROC (95% interval) |', "|---|---|---:|---:|---:|---:|"]
    for r in wide:
        lines.append(f"| {r['method']} | {r['role']} | {float(r['validation_threshold']):.8f} | {r['macro_f1']:.4f} [{r['macro_f1_ci_low']:.4f}, {r['macro_f1_ci_high']:.4f}] | {r['accuracy']:.4f} [{r['accuracy_ci_low']:.4f}, {r['accuracy_ci_high']:.4f}] | {r['auroc']:.4f} [{r['auroc_ci_low']:.4f}, {r['auroc_ci_high']:.4f}] |")
    lines += ["", 'test n=2067. The interval is the percentile 95% interval from clustering by 435 test papers and 1000 bootstrap resamples with replacement, resampling seed 20261216, fixed validation threshold. The four frozen scoring paths do not report training seed standard deviation.', "", "The M4 differences and m=15 Holm results that hold under both the main protocol and the official single-window protocol are in E3_vs_M4_summary.json. DoveScore is not part of E3's m=15 family; its recovery status is in E2. Formal results do not change this table or the locked m=15 correction.", ""]
    (E3_ROOT / "results" / "E3_report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("E3_EVAL_OK", flush=True)


if __name__ == "__main__":
    main()
