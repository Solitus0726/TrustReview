#!/usr/bin/env python3
# Summarize locked E12 test results and compute paper-cluster bootstrap intervals.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from e12_common import BOOT_B, BOOT_SEED, METRICS, compute_metrics, read_json, write_json


MAIN_METRICS = ["accuracy", "macro_f1", "auroc"]


def get_test_path(root, task, classifier, seed):
    return root / "runs" / "test" / task / classifier / f"seed_{int(seed)}.json"


def bootstrap_task(task, ex_test, predictions, scores, report_mode, classifiers):
    papers = sorted(set(ex_test["paper_uid"].astype(str).tolist()))
    n_papers = len(papers)
    rows_by_paper = {p: np.flatnonzero(ex_test["paper_uid"].astype(str).to_numpy() == p) for p in papers}
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, n_papers, size=(BOOT_B, n_papers))
    boot = {}
    summary = []
    labels = ex_test["label"].to_numpy(dtype=np.int64)
    for classifier in classifiers:
        mode = report_mode[(task, classifier)]
        seeds_used = [0, 1, 2, 3, 4] if mode == "seed_variance" else [0]
        vals = {m: np.zeros(BOOT_B, dtype=np.float64) for m in METRICS}
        for b in range(BOOT_B):
            idx = np.concatenate([rows_by_paper[papers[j]] for j in draws[b]])
            for seed in seeds_used:
                mm = compute_metrics(labels[idx], predictions[(task, classifier, seed)][idx], scores[(task, classifier, seed)][idx])
                for m in METRICS:
                    vals[m][b] += mm[m] / len(seeds_used)
        for m in METRICS:
            key = f"{task}__{classifier}__{m}"
            boot[key] = vals[m]
            summary.append({
                "task": task, "classifier": classifier, "metric": m,
                "boot_mean": float(vals[m].mean()),
                "ci_low": float(np.percentile(vals[m], 2.5)),
                "ci_high": float(np.percentile(vals[m], 97.5)),
            })
    return boot, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e12-root", default=str(Path(__file__).resolve().parents[1]))
    args = ap.parse_args()
    root = Path(args.e12_root)
    cfg = read_json(root / "configs" / "E12_config.json")
    contexts = read_json(root / "data" / "E12_contexts.json")
    examples = pd.read_csv(root / "data" / "E12_examples.csv", keep_default_na=False)
    selected = read_json(root / "results" / "E12_selected_configs.json")

    test_rows = []
    all_predictions = {}
    all_scores = {}
    pred_rows = []
    for task in cfg["tasks"]:
        c = contexts[task]
        test_idx = np.asarray(c["test"], dtype=np.int64)
        ex_test = examples.iloc[test_idx].reset_index(drop=True)
        y_test = ex_test["label"].to_numpy(dtype=np.int64)
        expected_ids = ex_test["example_id"].astype(str).tolist()
        for classifier in ["linear_svm", "logistic_regression"]:
            c_sel = float(selected[task][classifier]["selected_C"])
            by_seed = []
            for seed in cfg["seeds"]:
                r = read_json(get_test_path(root, task, classifier, seed))
                if float(r["C"]) != c_sel or int(r["seed"]) != int(seed):
                    raise ValueError("test config mismatch " + str(get_test_path(root, task, classifier, seed)))
                if int(r["n_test"]) != len(test_idx):
                    raise ValueError("test length mismatch")
                mm = r["metrics"]
                if int(mm["n"]) != len(test_idx) or int(mm["n_pos"]) != int(y_test.sum()):
                    raise ValueError("metric count mismatch")
                by_seed.append(r)
                all_predictions[(task, classifier, seed)] = np.asarray(r["pred"], dtype=np.int64)
                all_scores[(task, classifier, seed)] = np.asarray(r["score"], dtype=np.float64)
                for i, eid in enumerate(expected_ids):
                    pred_rows.append({
                        "task": task, "classifier": classifier, "seed": int(seed), "example_id": eid,
                        "review_uid": str(ex_test.iloc[i]["review_uid"]),
                        "paper_uid": str(ex_test.iloc[i]["paper_uid"]),
                        "label": int(y_test[i]), "score": float(r["score"][i]), "pred": int(r["pred"][i]),
                    })
                test_rows.append({
                    "task": task, "classifier": classifier, "C": c_sel, "seed": int(seed),
                    **{k: float(mm[k]) for k in ["accuracy", "macro_f1", "micro_f1", "auroc", "selection_score", "precision", "recall", "fpr"]},
                    "n": int(mm["n"]), "n_pos": int(mm["n_pos"]), "n_neg": int(mm["n_neg"]),
                    "tn": int(mm["tn"]), "fp": int(mm["fp"]), "fn": int(mm["fn"]), "tp": int(mm["tp"]),
                    "fit_seconds": float(r["fit_seconds"]), "n_iter": r.get("n_iter"),
                    "warnings": len(r.get("convergence_warnings", [])), "score_type": r.get("score_type"),
                })
    per_seed = pd.DataFrame(test_rows).sort_values(["task", "classifier", "seed"])
    per_seed.to_csv(root / "results" / "E12_test_per_seed.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(root / "results" / "E12_test_predictions_long.csv", index=False)

    # D4: compare the five seed predictions and three main metrics.
    variance_decision = {"rule": "E12-D4", "criteria": "five-seed per-example predicted labels and Accuracy/Macro-F1/AUROC; continuous scores ignored when labels and metrics agree",
                         "tasks": {}}
    report_mode = {}
    for task in cfg["tasks"]:
        variance_decision["tasks"][task] = {}
        for classifier in ["linear_svm", "logistic_regression"]:
            preds = [all_predictions[(task, classifier, s)] for s in cfg["seeds"]]
            labels_equal = all(np.array_equal(preds[0], p) for p in preds[1:])
            metrics_equal = {}
            for m in MAIN_METRICS:
                vals = per_seed[(per_seed.task == task) & (per_seed.classifier == classifier)].sort_values("seed")[m].to_numpy(dtype=np.float64)
                metrics_equal[m] = bool(np.array_equal(vals, np.full_like(vals, vals[0])))
            variance = not (labels_equal and all(metrics_equal.values()))
            mode = "seed_variance" if variance else "fixed_single"
            report_mode[(task, classifier)] = mode
            variance_decision["tasks"][task][classifier] = {
                "variance_detected": bool(variance),
                "predicted_labels_identical": bool(labels_equal),
                "main_metrics_identical": metrics_equal,
                "report_mode": mode,
                "n_seeds": 5,
            }
    write_json(root / "results" / "E12_seed_variance_decision.json", variance_decision)

    bootstrap_all = {}
    boot_rows = []
    for task in cfg["tasks"]:
        ex_test = examples.iloc[np.asarray(contexts[task]["test"], dtype=np.int64)].reset_index(drop=True)
        boot, rows = bootstrap_task(task, ex_test, all_predictions, all_scores, report_mode, ["linear_svm", "logistic_regression"])
        bootstrap_all.update(boot)
        boot_rows.extend(rows)
    np.savez_compressed(root / "results" / "E12_bootstrap_values.npz", **bootstrap_all)
    boot_df = pd.DataFrame(boot_rows).sort_values(["task", "classifier", "metric"]).reset_index(drop=True)
    boot_df.to_csv(root / "results" / "E12_bootstrap_summary.csv", index=False)

    summary_rows = []
    for task in cfg["tasks"]:
        for classifier in ["linear_svm", "logistic_regression"]:
            g = per_seed[(per_seed.task == task) & (per_seed.classifier == classifier)].sort_values("seed")
            for m in METRICS:
                vals = g[m].to_numpy(dtype=np.float64)
                mode = report_mode[(task, classifier)]
                b = boot_df[(boot_df.task == task) & (boot_df.classifier == classifier) & (boot_df.metric == m)].iloc[0]
                if mode == "seed_variance":
                    estimate = float(vals.mean())
                    sd = float(vals.std(ddof=1))
                else:
                    estimate = float(vals[0])
                    sd = None
                summary_rows.append({"task": task, "classifier": classifier, "metric": m, "report_mode": mode,
                                     "estimate": estimate, "sd": sd, "boot_mean": float(b.boot_mean),
                                     "ci_low": float(b.ci_low), "ci_high": float(b.ci_high), "n_seeds": 5})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(root / "results" / "E12_full_metrics_summary.csv", index=False)
    summary[summary.metric.isin(MAIN_METRICS)].to_csv(root / "results" / "E12_main_metrics_summary.csv", index=False)
    print(summary[summary.metric.isin(MAIN_METRICS)].to_string(index=False))
    print("BOOTSTRAP_OK", len(boot_df))


if __name__ == "__main__":
    main()
