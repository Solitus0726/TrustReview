#!/usr/bin/env python3
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
E13 = HERE.parent
PAPER = HERE.parents[4]
sys.path.insert(0, str(HERE))
from audit_e13 import holm, metrics_from_logits, verdict, weighted_metrics


METRICS = ["macro_f1", "accuracy", "auroc"]
VARIANTS = {
    "A1_no_consistency": "w/o consistency cues",
    "A2_no_cross_review": "w/o inter-review context",
    "A3_no_tfidf": "w/o TF-IDF text features",
    "A4_no_gated_residual": "w/o gated residual",
}
SEEDS = list(range(5))


def main():
    weights_path = PAPER / "src/trustreview/scoring_baselines/alignscore_dovescore/results/bootstrap_test_weights.npz"
    weights = np.load(weights_path)["weights"].astype(np.float64)
    old_full = {}
    for seed in SEEDS:
        z = np.load(E13 / "reference/full_2t" / ("seed_%d/test_predictions.npz" % seed), allow_pickle=False)
        old_full[seed] = z
    labels = old_full[0]["label"].astype(np.int64)
    e4 = pd.read_csv(PAPER / "src/trustreview/training/main_reference/results/E4_per_seed.csv")
    e4 = e4[(e4["group"] == "M4|2t") & (e4["seed"] < 5)].sort_values("seed")
    assert len(e4) == 5
    old_metrics = {m: np.array([metrics_from_logits(old_full[s]["label"], old_full[s]["logits"])[m] for s in SEEDS]) for m in METRICS}
    for m in METRICS:
        np.testing.assert_allclose(old_metrics[m], e4[m].to_numpy(), rtol=0, atol=5e-7)
        assert np.allclose(old_metrics[m].mean(), e4[m].mean())
    old_boot = {}
    for m in METRICS:
        arr = []
        for s in SEEDS:
            p = old_full[s]["prob"].astype(np.float64)
            arr.append(np.array([weighted_metrics(labels, p[:, 1], 0.5, weights[b])[m] for b in range(len(weights))]))
        old_boot[m] = np.stack(arr)
    rows = []
    for vid, label in VARIANTS.items():
        variant = {}
        vboot = {}
        for m in METRICS:
            vals = []
            arr = []
            for s in SEEDS:
                z = np.load(E13 / "runs" / vid / ("seed_%d/test_predictions.npz" % s), allow_pickle=False)
                assert np.array_equal(z["label"].astype(np.int64), labels)
                assert np.array_equal(z["node_id"], old_full[s]["node_id"])
                prob = z["prob"].astype(np.float64)
                vals.append(metrics_from_logits(z["label"], z["logits"])[m])
                arr.append(np.array([weighted_metrics(labels, prob[:, 1], 0.5, weights[b])[m] for b in range(len(weights))]))
            variant[m] = np.array(vals)
            vboot[m] = np.stack(arr)
        for m in METRICS:
            db = vboot[m].mean(axis=0) - old_boot[m].mean(axis=0)
            lo, hi = np.quantile(db, [0.025, 0.975])
            n_pos = int((db > 0).sum())
            p_raw = float(2.0 * min(n_pos, len(db) - n_pos) / len(db))
            rows.append({
                "variant": vid, "label": label, "reference": "E4_main_full_seed0-4", "metric": m,
                "variant_mean": float(variant[m].mean()), "full_mean": float(old_metrics[m].mean()),
                "delta_variant_minus_full": float(variant[m].mean() - old_metrics[m].mean()),
                "ci_low": float(lo), "ci_high": float(hi), "p_raw_two_sided": p_raw,
                "n_boot_valid": len(db), "n_bootstrap_diffs_positive": n_pos,
                "k_variant_gt_full_seeds": int((variant[m] > old_metrics[m]).sum()), "n_seed_pairs": len(SEEDS),
            })
    for r, p in zip(rows, holm([r["p_raw_two_sided"] for r in rows])):
        r["p_holm_m12"] = float(p)
        r["verdict"] = verdict(r["ci_low"], r["ci_high"], p)
    out = E13 / "results/E13_confirmatory_12_reuseE4.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    audit = {
        "purpose": "RQ2 contrasts using the original E4 main full five-seed result as reference.",
        "full_predictions": "E13/reference/full_2t (verified equal to E4_per_seed M4|2t seeds 0-4)",
        "variant_predictions": "E13/runs",
        "weights": "E2 bootstrap_test_weights.npz",
        "n_bootstrap": len(weights),
        "bootstrap_seed": int(np.load(weights_path)["seed"]),
        "old_reference_means": {m: float(old_metrics[m].mean()) for m in METRICS},
        "old_reference_sample_sds": {m: float(old_metrics[m].std(ddof=1)) for m in METRICS},
        "all_60_seed_level_differences_negative": bool(all(
            np.all(metrics_from_logits(np.load(E13 / "runs" / vid / ("seed_%d/test_predictions.npz" % s), allow_pickle=False)["label"], np.load(E13 / "runs" / vid / ("seed_%d/test_predictions.npz" % s), allow_pickle=False)["logits"])[m] < old_metrics[m][s] for s in SEEDS)
            for vid in VARIANTS for m in METRICS)),
    }
    with (E13 / "results/E13_rq2_reuse_e4_recompute_audit.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(pd.DataFrame(rows)[["variant", "metric", "delta_variant_minus_full", "ci_low", "ci_high", "p_raw_two_sided", "p_holm_m12", "verdict"]].to_string(index=False))
    print("all_60_seed_level_differences_negative", audit["all_60_seed_level_differences_negative"])


if __name__ == "__main__":
    main()
