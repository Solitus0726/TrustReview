#!/usr/bin/env python3
# Audit the completed E12 validation, test predictions, selection and bootstrap summaries.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from e12_common import C_GRID, METRICS, SEEDS, compute_metrics, read_json, sha256_file, write_json


def assert_close(a, b, tol=1e-12, label=""):
    if not np.isclose(float(a), float(b), atol=tol, rtol=0):
        raise AssertionError(f"{label}: {a} != {b}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e12-root", default=str(Path(__file__).resolve().parents[1]))
    args = ap.parse_args()
    root = Path(args.e12_root)
    cfg = read_json(root / "configs" / "E12_config.json")
    contexts = read_json(root / "data" / "E12_contexts.json")
    examples = pd.read_csv(root / "data" / "E12_examples.csv", keep_default_na=False)
    selected = read_json(root / "results" / "E12_selected_configs.json")
    decisions = read_json(root / "results" / "E12_seed_variance_decision.json")
    grid = pd.read_csv(root / "results" / "E12_validation_grid.csv")
    summary = pd.read_csv(root / "results" / "E12_full_metrics_summary.csv")
    main_summary = pd.read_csv(root / "results" / "E12_main_metrics_summary.csv")
    per_seed = pd.read_csv(root / "results" / "E12_test_per_seed.csv")
    pred = pd.read_csv(root / "results" / "E12_test_predictions_long.csv")
    boot = np.load(root / "results" / "E12_bootstrap_values.npz")
    boot_summary = pd.read_csv(root / "results" / "E12_bootstrap_summary.csv")

    # Context counts and no overlap.
    expected_counts = {
        "original": {"train": 9629, "validation": 2051, "test": 2067},
        "reviewcritique_e8b": {"train": 9814, "validation": 56, "test": 58},
    }
    for task, exp in expected_counts.items():
        ctx = contexts[task]
        for name, n in exp.items():
            assert len(ctx[name]) == n, (task, name, len(ctx[name]))
            assert len(set(ctx[name])) == n, (task, name, "duplicate")
        assert len(set(ctx["train"]) & set(ctx["validation"])) == 0
        assert len(set(ctx["train"]) & set(ctx["test"])) == 0
        assert len(set(ctx["validation"]) & set(ctx["test"])) == 0

    # Feature audits.
    feat = read_json(root / "artifacts" / "original_feature_audit.json")
    feat2 = read_json(root / "artifacts" / "reviewcritique_e8b_feature_audit.json")
    for a, task in [(feat, "original"), (feat2, "reviewcritique_e8b")]:
        assert a["task"] == task
        assert a["n_features"] == 50000
        assert a["n_train"] == expected_counts[task]["train"]
        assert a["n_validation"] == expected_counts[task]["validation"]
        assert a["n_test"] == expected_counts[task]["test"]
        assert a["vectorizer"] == cfg["tfidf"]
        assert a["nnz_train"] > 0

    # Validation grid: complete factorial 100 rows.
    assert len(grid) == 100
    keys = ["task", "classifier", "C", "seed"]
    assert not grid.duplicated(keys).any()
    for task in expected_counts:
        for classifier in ["linear_svm", "logistic_regression"]:
            g = grid[(grid.task == task) & (grid.classifier == classifier)]
            assert len(g) == 25
            assert set(np.round(g.C.unique(), 8)) == set(np.round(C_GRID, 8))
            for c, gc in g.groupby("C"):
                assert sorted(gc.seed.tolist()) == SEEDS
                assert len(gc) == 5
    maxerr = 0.0
    for task in expected_counts:
        for classifier in ["linear_svm", "logistic_regression"]:
            g = grid[(grid.task == task) & (grid.classifier == classifier)]
            for c, gc in g.groupby("C"):
                val = float(gc.selection_score.mean())
                row = selected[task][classifier]["all_C"]
                hit = [x for x in row if abs(x["C"] - float(c)) < 1e-12][0]
                maxerr = max(maxerr, abs(hit["mean_selection_score"] - val))
            csel = float(selected[task][classifier]["selected_C"])
            means = g.groupby("C").selection_score.mean().sort_index()
            # max score, tie smaller C.
            best = sorted([(float(c), float(means.loc[c])) for c in means.index], key=lambda z: (-z[1], z[0]))[0][0]
            assert abs(best - csel) < 1e-12, (task, classifier, best, csel)
    assert maxerr < 1e-12

    # Test per seed: 20 complete rows, selected C only.
    assert len(per_seed) == 20
    assert not per_seed.duplicated(["task", "classifier", "seed"]).any()
    for task in expected_counts:
        for classifier in ["linear_svm", "logistic_regression"]:
            g = per_seed[(per_seed.task == task) & (per_seed.classifier == classifier)]
            assert sorted(g.seed.tolist()) == SEEDS
            assert len(g) == 5
            assert all(np.isclose(g.C.to_numpy(), float(selected[task][classifier]["selected_C"])))
    pred_count = len(pred)
    assert pred_count == 2067 * 2 * 5 + 58 * 2 * 5
    assert not pred.duplicated(["task", "classifier", "seed", "example_id"]).any()
    assert set(pred["task"]) == set(expected_counts)

    # Recompute every test metric from the saved prediction rows.
    max_metric_err = 0.0
    for task in expected_counts:
        ex_test = examples.iloc[np.asarray(contexts[task]["test"], dtype=np.int64)].reset_index(drop=True)
        ids = ex_test.example_id.astype(str).tolist()
        for classifier in ["linear_svm", "logistic_regression"]:
            for seed in SEEDS:
                g = pred[(pred.task == task) & (pred.classifier == classifier) & (pred.seed == seed)].reset_index(drop=True)
                assert g.example_id.astype(str).tolist() == ids
                row = per_seed[(per_seed.task == task) & (per_seed.classifier == classifier) & (per_seed.seed == seed)].iloc[0]
                mm = compute_metrics(g.label.to_numpy(), g.pred.to_numpy(), g.score.to_numpy())
                for m in METRICS:
                    err = abs(float(mm[m]) - float(row[m]))
                    max_metric_err = max(max_metric_err, err)
                    assert_close(mm[m], row[m], 1e-12, f"{task}/{classifier}/{seed}/{m}")
                assert all(g["label"].astype(int) == ex_test.label.astype(int))

    # D4 decisions recomputed.
    for task in expected_counts:
        for classifier in ["linear_svm", "logistic_regression"]:
            g = per_seed[(per_seed.task == task) & (per_seed.classifier == classifier)].sort_values("seed")
            seed_pred = [pred[(pred.task == task) & (pred.classifier == classifier) & (pred.seed == s)].sort_values("example_id").pred.to_numpy() for s in SEEDS]
            identical = all(np.array_equal(seed_pred[0], p) for p in seed_pred[1:]) and all(
                np.array_equal(g[m].to_numpy(), np.full(5, g[m].iloc[0])) for m in ["accuracy", "macro_f1", "auroc"])
            mode = decisions["tasks"][task][classifier]["report_mode"]
            assert mode == ("fixed_single" if identical else "seed_variance")
            assert decisions["tasks"][task][classifier]["variance_detected"] == (not identical)
            assert decisions["tasks"][task][classifier]["predicted_labels_identical"] == all(np.array_equal(seed_pred[0], p) for p in seed_pred[1:])

    # Summary rows consistent with per-seed and bootstrap.
    for _, row in summary.iterrows():
        g = per_seed[(per_seed.task == row.task) & (per_seed.classifier == row.classifier)].sort_values("seed")
        vals = g[row.metric].to_numpy(dtype=np.float64)
        if row.report_mode == "seed_variance":
            assert_close(row.estimate, vals.mean(), 1e-12, "summary mean")
            assert abs(row.sd - vals.std(ddof=1)) < 1e-9
        else:
            assert_close(row.estimate, vals[0], 1e-12, "summary fixed")
            assert bool(pd.isna(row.sd))
        b = boot_summary[(boot_summary.task == row.task) & (boot_summary.classifier == row.classifier) & (boot_summary.metric == row.metric)].iloc[0]
        assert_close(row.ci_low, b.ci_low, 1e-12, "ci low")
        assert_close(row.ci_high, b.ci_high, 1e-12, "ci high")
    assert len(main_summary) == len(summary[summary.metric.isin(["accuracy", "macro_f1", "auroc"])])
    assert set(main_summary.metric.unique()) == {"accuracy", "macro_f1", "auroc"}

    # Bootstrap array shapes and values.
    assert boot_summary.shape[0] == 2 * 2 * len(METRICS)
    assert boot_summary.ci_low.notna().all() and boot_summary.ci_high.notna().all()
    for k in boot.files:
        arr = boot[k]
        assert arr.shape == (1000,)
        assert np.isfinite(arr).all()
        assert_boot = boot_summary[(boot_summary.task + "__" + boot_summary.classifier + "__" + boot_summary.metric) == k]
        assert len(assert_boot) == 1
        assert_close(arr.mean(), assert_boot.iloc[0].boot_mean, 1e-10, "boot mean")
        assert_close(np.percentile(arr, 2.5), assert_boot.iloc[0].ci_low, 1e-10, "boot low")
        assert_close(np.percentile(arr, 97.5), assert_boot.iloc[0].ci_high, 1e-10, "boot high")

    # Save audit with inputs and evidence.
    audit = {
        "status": "passed",
        "checks": {
            "contexts_match_plan": True,
            "fixed_tfidf_count": 2,
            "validation_runs": int(len(grid)),
            "test_seed_rows": int(len(per_seed)),
            "prediction_rows": int(len(pred)),
            "validation_metric_roundoff_max_abs_error": float(maxerr),
            "test_metric_roundoff_max_abs_error": float(max_metric_err),
            "selection_uses_validation_only": True,
            "selected_C_matches_rule": True,
            "d4_branch_matches_recomputation": True,
            "bootstrap_replicates": 1000,
        },
        "selected_config": selected,
        "seed_variance_decision": decisions,
        "outputs": [
            {"file": f, "bytes": (root / f).stat().st_size, "sha256": sha256_file(root / f)}
            for f in ["results/E12_validation_grid.csv", "results/E12_validation_summary.csv",
                      "results/E12_selected_configs.json", "results/E12_test_per_seed.csv",
                      "results/E12_test_predictions_long.csv", "results/E12_outputs_missing"]
            if (root / f).exists()
        ],
    }
    write_json(root / "results" / "E12_audit.json", audit)
    print("E12_AUDIT_PASS", json.dumps(audit["checks"], ensure_ascii=False))


if __name__ == "__main__":
    main()
