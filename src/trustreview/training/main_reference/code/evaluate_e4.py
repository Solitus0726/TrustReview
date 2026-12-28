#!/usr/bin/env python
"""Compute E4 per-seed metrics and the predeclared 12-test confirmatory family."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

E4_ROOT = Path(__file__).resolve().parents[1]
PAPER_ROOT = E4_ROOT.parent
sys.path.insert(0, str(PAPER_ROOT))
import baseline_common as bc

METRICS = ["macro_f1", "accuracy", "auroc"]
NEW_ARMS = [("M4|3t", "e4_m4_3t"), ("M4|2t+writes", "e4_m4_2t_writes")]
CONTRASTS = [
    ("total", "M4|3t", "M4|2t", 'Total effect: fully recovers the original three types of relations'),
    ("add", "M4|2t+writes", "M4|2t", 'Effect of adding the reviewer-author edge'),
    ("extra", "M4|3t", "M4|2t+writes", 'Incremental effect of relations unique to the original version'),
    ("feature", "M4|3t", "M0|3t", 'Consistency feature gain'),
]
SEEDS = [0, 1, 2, 3, 4]


def point_metrics(labels, prob):
    pred = prob.argmax(axis=1)
    return {
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "accuracy": float(accuracy_score(labels, pred)),
        "auroc": float(roc_auc_score(labels, prob[:, 1])),
    }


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit = json.loads(Path(args.audit).read_text(encoding="utf-8"))
    if not audit.get("all_passed"):
        raise ValueError("reuse audit did not pass")
    split = bc.load_inputs("test")
    labels = np.asarray([r["label"] for r in split], dtype=np.int64)
    test_rows = np.asarray([r["row_id"] for r in split], dtype=np.int64)
    n = len(labels)
    wnpz = np.load(bc.E2_ROOT / "results/bootstrap_test_weights.npz", allow_pickle=False)
    weights = wnpz["weights"].astype(np.float64)
    if weights.shape != (1000, n):
        raise ValueError("bootstrap weights shape")
    if not np.array_equal(wnpz["row_ids"].astype(np.int64), test_rows):
        raise ValueError("bootstrap row_ids misaligned")
    expected_sha = "cf06edbb74a5c05743894d47a5a06d628b86b59592d2a1ca666d173f9dd8a493"
    if bc.sha256_file(bc.E2_ROOT / "results/bootstrap_test_weights.npz") != expected_sha:
        raise ValueError("bootstrap weights file changed")

    records = {}
    probs = {}

    def add_arm(label, seed, prob, source, epoch=None, wall=None):
        if prob.shape != (n, 2) or not np.isfinite(prob).all():
            raise ValueError("bad probability for {} seed {}".format(label, seed))
        pm = point_metrics(labels, prob)
        records.setdefault(label, {})[seed] = dict(pm, source=source, epochs=epoch, wall_seconds=wall)
        probs[(label, seed)] = prob.astype(np.float64)

    audit_keys = {"M4|2t": "M4_2t", "M0|2t": "M0_2t", "M0|3t": "M0_3t"}
    for label in ("M4|2t", "M0|2t", "M0|3t"):
        for seed_s, rec in audit["assets"][audit_keys[label]].items():
            seed = int(seed_s)
            z = np.load(rec["test_predictions"], allow_pickle=False)
            if not np.array_equal(z["node_id"].astype(np.int64), test_rows) or not np.array_equal(z["label"], labels):
                raise ValueError("old predictions misaligned {} {}".format(label, seed))
            prob = z["prob"].astype(np.float64)
            add_arm(label, seed, prob, rec["test_predictions"], rec.get("epochs"), rec.get("wall_seconds"))

    for label, dirname in NEW_ARMS:
        for seed in SEEDS:
            d = Path(args.runs_root) / dirname / "seed_{}".format(seed)
            z = np.load(d / "test_predictions.npz", allow_pickle=False)
            if not np.array_equal(z["node_id"].astype(np.int64), test_rows) or not np.array_equal(z["label"], labels):
                raise ValueError("new predictions misaligned {} {}".format(label, seed))
            if not np.array_equal(z["logits"].argmax(axis=1), (z["prob"][:, 1] >= 0.5).astype(np.int64)):
                raise ValueError("argmax/prob threshold mismatch {} {}".format(label, seed))
            vals = {}
            for line in (d / "result.txt").read_text(encoding="utf-8").splitlines():
                if ": " in line:
                    k, v = line.split(": ", 1)
                    vals[k.strip()] = v.strip()
            add_arm(label, seed, z["prob"].astype(np.float64), str(d),
                    int(vals["Epochs"]), float(vals["WallSeconds"]))

    # Weighted metric value for every arm, seed, metric and bootstrap replicate.
    # The points above use the original unweighted test set; these arrays are used only for intervals/p.
    boot = {}
    for label in ("M4|3t", "M4|2t+writes", "M4|2t", "M0|3t"):
        for m in METRICS:
            arr = []
            for seed in SEEDS:
                prob = probs[(label, seed)]
                per = np.empty(len(weights), dtype=np.float64)
                for b in range(len(weights)):
                    per[b] = bc.weighted_metrics(labels, prob[:, 1], 0.5, weights[b])[m]
                arr.append(per)
            boot[(label, m)] = np.stack(arr, axis=0)

    rows = []
    diffs_npz = {}
    for cname, a, b, desc in CONTRASTS:
        for m in METRICS:
            pa = np.array([records[a][s][m] for s in SEEDS], dtype=np.float64)
            pb = np.array([records[b][s][m] for s in SEEDS], dtype=np.float64)
            db = boot[(a, m)].mean(axis=0) - boot[(b, m)].mean(axis=0)
            lo, hi = np.quantile(db, [0.025, 0.975])
            n_pos = int(np.sum(db > 0))
            p_raw = float(2.0 * min(n_pos, len(db) - n_pos) / len(db))
            delta = float(pa.mean() - pb.mean())
            diffs_npz["{}__{}".format(cname, m)] = db.astype(np.float64)
            rows.append({
                "contrast": cname, "description": desc, "former": a, "latter": b, "metric": m,
                "former_mean": float(pa.mean()), "latter_mean": float(pb.mean()),
                "delta_former_minus_latter": delta,
                "ci_low": float(lo), "ci_high": float(hi),
                "p_raw_two_sided": p_raw, "n_boot_valid": int(len(db)),
                "n_bootstrap_diffs_positive": n_pos,
                "k_former_gt_latter_seeds": int(np.sum(pa > pb)), "n_seed_pairs": len(SEEDS),
            })
    p_holm = holm([r["p_raw_two_sided"] for r in rows])
    for r, p in zip(rows, p_holm):
        r["p_holm_m12"] = float(p)
        r["verdict"] = verdict(r["ci_low"], r["ci_high"], p)

    fields = ["contrast", "description", "former", "latter", "metric", "former_mean", "latter_mean",
              "delta_former_minus_latter", "ci_low", "ci_high", "p_raw_two_sided", "p_holm_m12",
              "n_boot_valid", "n_bootstrap_diffs_positive", "k_former_gt_latter_seeds", "n_seed_pairs", "verdict"]
    with (out / "E4_confirmatory_12.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    # Convenience views of the same single 12-test family, not separate corrections.
    with (out / "E4_vs_M4_2t.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([r for r in rows if r["contrast"] in ("total", "add")])
    with (out / "E4_nested_decomposition.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([r for r in rows if r["contrast"] in ("add", "extra")])
    with (out / "E4_vs_M0_3t.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([r for r in rows if r["contrast"] == "feature"])

    per_seed = []
    for label in ("M4|3t", "M4|2t+writes", "M4|2t", "M0|2t", "M0|3t"):
        for seed in sorted(records[label]):
            rec = records[label][seed]
            per_seed.append({"group": label, "seed": seed, "macro_f1": rec["macro_f1"],
                             "accuracy": rec["accuracy"], "auroc": rec["auroc"],
                             "epochs": rec.get("epochs"), "wall_seconds": rec.get("wall_seconds"),
                             "source": rec["source"]})
    with (out / "E4_per_seed.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "seed", "macro_f1", "accuracy", "auroc", "epochs",
                                           "wall_seconds", "source"])
        w.writeheader()
        w.writerows(per_seed)
    table_rows = []
    table_specs = [
        ("M4|3t", 'E4 new run', 5),
        ("M4|2t+writes", 'E4 new run', 5),
        ("M4|2t", 'seed 0-4 paired reference', 5),
        ("M4|2t", 'Historical reference over all 10 seeds', 10),
        ("M0|2t", 'Historical reference over all 10 seeds', 10),
        ("M0|3t", 'seed 0-4 paired reference', 5),
    ]
    for label, view, n in table_specs:
        seeds = sorted(records[label])[:n]
        rec = [records[label][s] for s in seeds]
        row = {"group": label, "view": view, "n": n}
        for m in METRICS:
            vals = np.array([x[m] for x in rec], dtype=np.float64)
            row[m + "_mean"] = float(vals.mean())
            row[m + "_sd"] = float(vals.std(ddof=1)) if n > 1 else None
        walls = [x.get("wall_seconds") for x in rec]
        epochs = [x.get("epochs") for x in rec]
        row["epochs_mean"] = float(np.mean(epochs)) if all(x is not None for x in epochs) else None
        row["wall_seconds_mean"] = float(np.mean(walls)) if all(x is not None for x in walls) else None
        table_rows.append(row)
    with (out / "E4_main_table.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "view", "n", "macro_f1_mean", "macro_f1_sd", "accuracy_mean",
                                           "accuracy_sd", "auroc_mean", "auroc_sd", "epochs_mean",
                                           "wall_seconds_mean"])
        w.writeheader()
        w.writerows(table_rows)
    np.savez_compressed(out / "E4_bootstrap_values.npz", **diffs_npz)
    summary = {
        "family_size": len(rows), "holm_m": 12, "alpha": 0.05, "equivalence_margin": 0.01,
        "bootstrap_reps": 1000, "bootstrap_seed": 20261216,
        "bootstrap_weights": str(bc.E2_ROOT / "results/bootstrap_test_weights.npz"),
        "bootstrap_weights_sha256": expected_sha,
        "delta_direction": "five-seed mean of former minus five-seed mean of latter, same seeds 0..4",
        "interpretation_rules": "CI and Holm-adjusted p decide superiority/equivalence; k/5 is descriptive only",
        "contrasts": rows,
        "n_seed_pairs": len(SEEDS), "seeds": SEEDS, "metrics": METRICS,
    }
    bc.write_json(out / "E4_summary.json", summary)
    print("wrote", out, "rows", len(rows))
    for r in rows:
        print(r["contrast"], r["metric"], "{:+.4f}".format(r["delta_former_minus_latter"]),
              "[{:+.4f},{:+.4f}]".format(r["ci_low"], r["ci_high"]),
              "p_raw={:.4f}".format(r["p_raw_two_sided"]), "p_holm={:.4f}".format(r["p_holm_m12"]),
              r["verdict"])


if __name__ == "__main__":
    main()
