#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


HERE = Path(__file__).resolve().parent
E13 = HERE.parent
PAPER = HERE.parents[2]
METRICS = ["macro_f1", "accuracy", "auroc"]
SEEDS = list(range(5))
VARIANTS = [
    ("full", "TrustReview (Full), matched V100 retrain", "full"),
    ("A1_no_consistency", "w/o consistency cues", "A1_no_consistency"),
    ("A2_no_cross_review", "w/o cross-review context", "A2_no_cross_review"),
    ("A3_no_tfidf", "w/o TF-IDF text features", "A3_no_tfidf"),
    ("A4_no_gated_residual", "w/o gated residual", "A4_no_gated_residual"),
]
BOOT_SHA = "cf06edbb74a5c05743894d47a5a06d628b86b59592d2a1ca666d173f9dd8a493"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def metrics_from_logits(labels, logits):
    pred = logits.argmax(axis=1)
    z = logits - logits.max(axis=1, keepdims=True)
    ez = np.exp(z)
    prob = ez / (ez.sum(axis=1, keepdims=True) + 1e-12)
    return {
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "accuracy": float(accuracy_score(labels, pred)),
        "auroc": float(roc_auc_score(labels, prob[:, 1])),
    }


def weighted_metrics(labels, scores, threshold, weights):
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    pred = (s >= float(threshold)).astype(np.int64)
    total = float(w.sum())
    acc = float(np.sum(w * (pred == y)) / total)
    tp = float(np.sum(w * (y == 1) * (pred == 1)))
    fn = float(np.sum(w * (y == 1) * (pred == 0)))
    fp = float(np.sum(w * (y == 0) * (pred == 1)))
    tn = float(np.sum(w * (y == 0) * (pred == 0)))
    f1_pos = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    f1_neg = (2.0 * tn / (2.0 * tn + fn + fp)) if (2 * tn + fn + fp) else 0.0
    auc = float(roc_auc_score(y, s, sample_weight=w))
    return {"macro_f1": float((f1_pos + f1_neg) / 2.0), "accuracy": acc, "auroc": auc}


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def verdict(lo, hi, p_holm):
    if lo > 0.01 and p_holm < 0.05:
        return 'The former is superior'
    if hi < -0.01 and p_holm < 0.05:
        return 'The latter is superior'
    if lo > -0.01 and hi < 0.01:
        return 'equivalent'
    return 'Uncertain'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e13-root", default=str(E13))
    args = ap.parse_args()
    root = Path(args.e13_root)
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    wnpz = np.load(PAPER / 'Stage 1' / "E2" / "results" / "bootstrap_test_weights.npz", allow_pickle=False)
    weights = wnpz["weights"].astype(np.float64)
    assert sha256_file(PAPER / 'Stage 1' / "E2" / "results" / "bootstrap_test_weights.npz") == BOOT_SHA
    assert weights.shape == (1000, 2067)

    records = {}
    probs = {}
    audit_checks = []
    ref_labels = None
    ref_ids = None
    for vid, label, slug in VARIANTS:
        for seed in SEEDS:
            d = root / "runs" / slug / ("seed_%d" % seed)
            assert (d / "complete.json").is_file(), d
            result = json.loads((d / "result.json").read_text(encoding="utf-8"))
            assert result["variant_id"] == vid and result["seed"] == seed
            z = np.load(d / "test_predictions.npz", allow_pickle=False)
            ids = z["node_id"].astype(np.int64)
            y = z["label"].astype(np.int64)
            logits = z["logits"]
            p = z["prob"].astype(np.float64)
            assert len(y) == 2067 and logits.shape == (2067, 2) and p.shape == (2067, 2)
            assert np.isfinite(logits).all() and np.isfinite(p).all()
            assert np.array_equal(ids, wnpz["row_ids"].astype(np.int64)), (vid, seed, "node order")
            if ref_labels is None:
                ref_labels, ref_ids = y, ids
            assert np.array_equal(y, ref_labels) and np.array_equal(ids, ref_ids)
            assert not np.any(logits.argmax(axis=1) != (p[:, 1] >= 0.5).astype(np.int64)), "threshold tie"
            pm = metrics_from_logits(y, logits)
            pred = logits.argmax(axis=1)
            tn = int(np.sum((y == 0) & (pred == 0)))
            fp = int(np.sum((y == 0) & (pred == 1)))
            fn = int(np.sum((y == 1) & (pred == 0)))
            tp = int(np.sum((y == 1) & (pred == 1)))
            for m in METRICS:
                assert abs(pm[m] - float(result["test"][m])) < 1e-10, (vid, seed, m)
            assert result["test"]["n"] == 2067 and result["test"]["n_pos"] == int(y.sum())
            rec = dict(pm)
            rec.update(tn=tn, fp=fp, fn=fn, tp=tp)
            rec.update(
                epochs=result["epochs_completed"],
                wall_seconds=result["wall_seconds"],
                val_score=result["best_val_score"],
                best_epoch=result["best_epoch"],
                config_variant=result["variant_id"],
            )
            records.setdefault(vid, {})[seed] = rec
            probs[(vid, seed)] = p.astype(np.float64)
            cm = {"variant": vid, "seed": seed, "tn": tn, "fp": fp, "fn": fn, "tp": tp}
            with (d / "confusion.json").open("w", encoding="utf-8", newline="\n") as f:
                json.dump(cm, f, ensure_ascii=False, indent=2)
                f.write("\n")
            audit_checks.append({"variant": vid, "seed": seed, "n": len(y), "metrics_recomputed": True})
    assert all(len(records[v]) == 5 for v, _, _ in VARIANTS)

    # The E4 original Full predictions remain an independent reproducibility reference.
    # They are not the matched comparator after the D1 gate failure.
    e4rows = list(csv.DictReader(open(PAPER / 'Stage 1' / "E4" / "results" / "E4_per_seed.csv", encoding="utf-8")))
    e4full = {int(r["seed"]): r for r in e4rows if r["group"] == "M4|2t" and int(r["seed"]) <= 4}
    assert len(e4full) == 5
    e4_metrics = {}
    for seed in SEEDS:
        z = np.load(root / "reference" / "full_2t" / ("seed_%d" % seed) / "test_predictions.npz", allow_pickle=False)
        e4_metrics[seed] = metrics_from_logits(z["label"].astype(np.int64), z["logits"])
        for m in METRICS:
            assert abs(e4_metrics[seed][m] - float(e4full[seed][m])) < 1e-12

    with (out / "E13_full_retrain_vs_E4.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["seed", "metric", "e4_original", "v100_matched_retrain", "delta_retrain_minus_e4"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for seed in SEEDS:
            for m in METRICS:
                w.writerow(
                    {
                        "seed": seed,
                        "metric": m,
                        "e4_original": e4_metrics[seed][m],
                        "v100_matched_retrain": records["full"][seed][m],
                        "delta_retrain_minus_e4": records["full"][seed][m] - e4_metrics[seed][m],
                    }
                )

    with (out / "E13_per_seed.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["variant", "label", "seed", "macro_f1", "accuracy", "auroc", "tn", "fp", "fn", "tp", "val_score", "best_epoch", "epochs", "wall_seconds"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for vid, label, _ in VARIANTS:
            for seed in SEEDS:
                r = records[vid][seed]
                w.writerow({"variant": vid, "label": label, "seed": seed, **{k: r[k] for k in ["macro_f1", "accuracy", "auroc", "tn", "fp", "fn", "tp", "val_score", "best_epoch", "epochs", "wall_seconds"]}})

    summary_rows = []
    for vid, label, _ in VARIANTS:
        rr = [records[vid][s] for s in SEEDS]
        row = {"variant": vid, "label": label, "n": 5}
        for m in METRICS:
            arr = np.array([r[m] for r in rr], dtype=np.float64)
            row[m + "_mean"] = float(arr.mean())
            row[m + "_sd"] = float(arr.std(ddof=1))
        for k in ["epochs", "wall_seconds"]:
            vals = [r[k] for r in rr if r[k] is not None]
            row[k + "_mean"] = float(np.mean(vals)) if vals else None
        summary_rows.append(row)
    with (out / "E13_main_metrics_summary.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["variant", "label", "n"] + [m + x for m in METRICS for x in ["_mean", "_sd"]] + ["epochs_mean", "wall_seconds_mean"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)

    boot = {}
    for vid, label, _ in VARIANTS:
        for m in METRICS:
            arr = []
            for seed in SEEDS:
                prob = probs[(vid, seed)]
                per = np.empty(len(weights), dtype=np.float64)
                for b in range(len(weights)):
                    per[b] = weighted_metrics(ref_labels, prob[:, 1], 0.5, weights[b])[m]
                arr.append(per)
            boot[(vid, m)] = np.stack(arr, axis=0)

    rows = []
    diffs_npz = {}
    for vid, label, _ in VARIANTS[1:]:
        for m in METRICS:
            pv = np.array([records[vid][s][m] for s in SEEDS], dtype=np.float64)
            pf = np.array([records["full"][s][m] for s in SEEDS], dtype=np.float64)
            db = boot[(vid, m)].mean(axis=0) - boot[("full", m)].mean(axis=0)
            lo, hi = np.quantile(db, [0.025, 0.975])
            n_pos = int(np.sum(db > 0))
            p_raw = float(2.0 * min(n_pos, len(db) - n_pos) / len(db))
            diffs_npz["%s__%s" % (vid, m)] = db.astype(np.float64)
            rows.append(
                {
                    "contrast": "%s_minus_full" % vid,
                    "variant": vid,
                    "variant_label": label,
                    "full": "full",
                    "metric": m,
                    "variant_mean": float(pv.mean()),
                    "full_mean": float(pf.mean()),
                    "delta_variant_minus_full": float(pv.mean() - pf.mean()),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "p_raw_two_sided": p_raw,
                    "n_boot_valid": int(len(db)),
                    "n_bootstrap_diffs_positive": n_pos,
                    "k_variant_gt_full_seeds": int(np.sum(pv > pf)),
                    "n_seed_pairs": len(SEEDS),
                }
            )
    p_holm = holm([r["p_raw_two_sided"] for r in rows])
    for r, p in zip(rows, p_holm):
        r["p_holm_m12"] = float(p)
        r["verdict"] = verdict(r["ci_low"], r["ci_high"], p)
    fields = ["contrast", "variant", "variant_label", "full", "metric", "variant_mean", "full_mean",
              "delta_variant_minus_full", "ci_low", "ci_high", "p_raw_two_sided", "p_holm_m12",
              "n_boot_valid", "n_bootstrap_diffs_positive", "k_variant_gt_full_seeds", "n_seed_pairs", "verdict"]
    with (out / "E13_confirmatory_12.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "E13_bootstrap_values.npz", **diffs_npz)

    out_summary = {
        "schema": "E13-ablation-v1",
        "n_variants": 4,
        "n_new_runs": 20,
        "n_full_reference_seeds": 5,
        "n_test": 2067,
        "seed": list(range(5)),
        "metrics": METRICS,
        "delta_direction": "variant minus full, mean of five seeds",
        "bootstrap_reps": 1000,
        "bootstrap_seed": int(wnpz["seed"]),
        "bootstrap_rows_match": True,
        "holm_m": 12,
        "equivalence_margin": 0.01,
        "summary": summary_rows,
        "contrasts": rows,
        "all_checks_passed": True,
        "full_reference_for_confirmatory_contrasts": "runs/full V100 matched retrain after D1 gate failure",
        "e4_gate_passed": False,
        "e4_original_full_used_only_as_reproducibility_reference": True,
    }
    with (out / "E13_summary.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(out_summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with (out / "E13_audit.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(
            {
                "all_checks_passed": True,
                "n_runs_checked": len(audit_checks),
                "all_node_ids_order_and_labels_equal": True,
                "metrics_recomputed_match_result_json": True,
                "e4_full_per_seed_values_match": True,
                "bootstrap_weights_sha256": BOOT_SHA,
                "holm_m": 12,
                "checks": audit_checks,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")
    print(json.dumps({"summary": summary_rows, "contrasts": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
