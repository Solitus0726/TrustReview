#!/usr/bin/env python3
# Evaluate the 40 E10 baseline runs on the self-built fixed original-review split.

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


TRAINABLE = ["fame", "dmgi", "gcn", "gat", "bphgnn", "mecch", "dcmgnn", "sbert"]
DISPLAY = {
    "fame": "FAME", "dmgi": "DMGI", "gcn": "GCN", "gat": "GAT", "bphgnn": "BPHGNN",
    "mecch": "MECCH", "dcmgnn": 'DCMGNN(task-adapted)',
    "sbert": 'SBERT(frozen MiniLM + task head)',
}
METRICS = ["accuracy", "macro_f1", "micro_f1", "auroc", "precision", "recall", "fpr"]
COUNT_FIELDS = ["n", "n_pos", "n_neg", "tn", "fp", "fn", "tp"]
MAIN = ["accuracy", "macro_f1", "auroc"]
BOOT_B = 1000
BOOT_SEED = 20261216


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def binary_metrics(y, score, pred):
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.int64)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    f1p = 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1n = 2.0 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    acc = (tp + tn) / len(y)
    return {
        "accuracy": float(acc), "macro_f1": float((f1p + f1n) / 2.0),
        "micro_f1": float(acc), "auroc": float(roc_auc_score(y, score)),
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "n": int(len(y)), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace/trustreview/src/trustreview/baselines/trainable/original")
    ap.add_argument("--source-csv", required=True)
    ap.add_argument("--source-split", required=True)
    ap.add_argument("--reference-csv", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.source_csv)
    split = pd.read_csv(args.source_split)
    assert len(raw) == len(split) == 13747 and split.row_id.tolist() == list(range(13747))
    test = split[split["split"] == "test"].sort_values("row_id").reset_index(drop=True)
    assert len(test) == 2067 and int(test["label"].sum()) == 992
    expected_uid = ["S%d" % int(i) for i in test.row_id]
    expected_y = test["label"].to_numpy(np.int64)
    paper_by_uid = dict(zip(expected_uid, test["Paper_id"].astype(str)))
    per_rows = []
    preds = {}
    long_parts = []
    audit = {"runs": 40, "expected_context": "original_fixed", "expected_protocol": "original",
             "expected_test_n": 2067, "expected_test_pos": 992, "max_abs_delta_to_result": {},
             "auroc_delta_runs": [], "tests": []}
    for key in TRAINABLE:
        for seed in range(5):
            rd = root / "runs" / key / "original_fixed" / "original" / f"seed{seed}"
            assert (rd / "complete.json").exists() and (rd / "result.json").exists(), rd
            rec = json.loads((rd / "result.json").read_text(encoding="utf-8"))
            assert rec["method"] == key and rec["context"] == "original_fixed" and rec["protocol"] == "original"
            assert int(rec["seed"]) == seed and int(rec["test_n"]) == 2067 and int(rec["test_pos"]) == 992
            z = np.load(rd / "test_predictions.npz", allow_pickle=True)
            assert {"review_uid", "logits", "prob", "label"}.issubset(set(z.files))
            uid = z["review_uid"].astype(str)
            if uid.tolist() != expected_uid:
                raise ValueError("test prediction order mismatch: %s seed%d" % (key, seed))
            y = z["label"].astype(np.int64)
            assert np.array_equal(y, expected_y)
            logits = z["logits"].astype(np.float64)
            prob = z["prob"].astype(np.float64)
            assert logits.shape == (2067, 2) and prob.shape == (2067, 2)
            assert np.isfinite(logits).all() and np.isfinite(prob).all()
            pcalc = softmax(logits)
            assert np.max(np.abs(pcalc - prob)) < 2e-6
            pred = np.argmax(logits, axis=1)
            mm = binary_metrics(y, pcalc[:, 1], pred)
            max_delta = 0.0
            for k in METRICS:
                delta = abs(float(mm[k]) - float(rec["test"][k]))
                max_delta = max(max_delta, delta)
                audit["max_abs_delta_to_result"][k] = max(audit["max_abs_delta_to_result"].get(k, 0.0), delta)
                if k == "auroc":
                    assert delta < 0.005, (key, seed, k, mm[k], rec["test"][k])
                else:
                    assert delta < 2e-8, (key, seed, k, mm[k], rec["test"][k])
            for k in COUNT_FIELDS:
                assert int(mm[k]) == int(rec["test"][k]), (key, seed, k, mm[k], rec["test"][k])
            if max_delta > 1e-12:
                audit["auroc_delta_runs"].append({
                    "method_key": key, "seed": seed,
                    "result_json_auroc": float(rec["test"]["auroc"]),
                    "saved_float32_auroc": float(mm["auroc"]),
                    "abs_delta": abs(float(mm["auroc"]) - float(rec["test"]["auroc"])),
                })
            frame = pd.DataFrame({
                "method_key": key, "method": DISPLAY[key], "seed": seed,
                "review_uid": uid, "paper_uid": [paper_by_uid[u] for u in uid],
                "node_id": z["node_id"].astype(np.int64) if "node_id" in z.files else -1,
                "label": y, "logit0": logits[:, 0], "logit1": logits[:, 1],
                "prob0": pcalc[:, 0], "prob1": pcalc[:, 1], "pred": pred,
            })
            preds[(key, seed)] = frame
            long_parts.append(frame)
            row = {
                "method_key": key, "method": DISPLAY[key], "seed": seed,
                "best_epoch": rec.get("best_epoch"), "epochs_completed": rec.get("epochs_completed"),
                "early_stop": rec.get("early_stop"),
                "elapsed_seconds": rec.get("elapsed_seconds", rec.get("wall_seconds")),
            }
            row.update({k: rec["test"][k] for k in METRICS + COUNT_FIELDS})
            row["auroc_recomputed_from_saved_float32"] = mm["auroc"]
            row["auroc_abs_delta"] = abs(float(mm["auroc"]) - float(rec["test"]["auroc"]))
            per_rows.append(row)
            audit["tests"].append({"method_key": key, "seed": seed, "max_abs_metric_delta": max_delta})
    per = pd.DataFrame(per_rows).sort_values(["method_key", "seed"]).reset_index(drop=True)
    assert len(per) == 40
    per.to_csv(out / "E10_original_per_seed.csv", index=False)
    pd.concat(long_parts, ignore_index=True).to_csv(
        out / "E10_original_predictions_long.csv.gz", index=False, compression="gzip"
    )

    papers = sorted(set(paper_by_uid.values()))
    assert len(papers) == 435
    paper_arr = np.asarray([paper_by_uid[u] for u in expected_uid])
    rows_by_paper = {p: np.flatnonzero(paper_arr == p) for p in papers}
    draws = np.random.default_rng(BOOT_SEED).integers(0, len(papers), size=(BOOT_B, len(papers)))
    boot = {}
    boot_rows = []
    for key in TRAINABLE:
        z = np.zeros((BOOT_B, len(METRICS)))
        for seed in range(5):
            p = preds[(key, seed)]
            y = p["label"].to_numpy(np.int64)
            prob = p["prob1"].to_numpy(np.float64)
            for b in range(BOOT_B):
                idx = np.concatenate([rows_by_paper[papers[j]] for j in draws[b]])
                mm = binary_metrics(y[idx], prob[idx], (prob[idx] >= 0.5).astype(np.int64))
                for j, m in enumerate(METRICS):
                    z[b, j] += mm[m] / 5.0
        for j, m in enumerate(METRICS):
            boot[f"{key}__{m}"] = z[:, j]
            g = per[per.method_key == key][m]
            boot_rows.append({
                "method_key": key, "method": DISPLAY[key], "family": "trainable", "metric": m,
                "mean": float(g.mean()), "sd": float(g.std(ddof=1)), "n_seeds": 5,
                "boot_mean": float(z[:, j].mean()), "ci_low": float(np.percentile(z[:, j], 2.5)),
                "ci_high": float(np.percentile(z[:, j], 97.5)),
            })
    np.savez(out / "E10_original_bootstrap_values.npz", **boot)
    summary = pd.DataFrame(boot_rows)
    summary.to_csv(out / "E10_original_summary.csv", index=False)
    summary[summary.metric.isin(MAIN)].to_csv(out / "E10_original_main_metrics_summary.csv", index=False)
    wide = []
    for key in TRAINABLE:
        g = summary[summary.method_key == key]
        row = {"method_key": key, "method": DISPLAY[key], "family": "trainable"}
        for m in MAIN:
            x = g[g.metric == m].iloc[0]
            row[m + "_mean"] = float(x["mean"])
            row[m + "_sd"] = float(x["sd"]) if not pd.isna(x["sd"]) else np.nan
            row[m + "_ci_low"] = float(x.ci_low)
            row[m + "_ci_high"] = float(x.ci_high)
        wide.append(row)
    pd.DataFrame(wide).to_csv(out / "E10_original_main_table_wide.csv", index=False)

    ref = pd.read_csv(args.reference_csv)
    ref = ref[(ref["group"] == "M4|2t") & (ref.seed.isin(range(5)))].sort_values("seed")
    assert ref["seed"].tolist() == list(range(5))
    delta_rows = []
    for key in TRAINABLE:
        g = per[per.method_key == key].sort_values("seed")
        assert g["seed"].tolist() == list(range(5))
        for m in MAIN:
            d = g[m].to_numpy(float) - ref[m].to_numpy(float)
            for seed, val in zip(range(5), d):
                delta_rows.append({
                    "method_key": key, "method": DISPLAY[key], "seed": seed, "metric": m,
                    "baseline": float(g[m].iloc[seed]), "m4": float(ref[m].iloc[seed]),
                    "delta_baseline_minus_m4": float(val),
                })
    delta = pd.DataFrame(delta_rows)
    delta.to_csv(out / "E10_original_vs_m4_per_seed.csv", index=False)
    ds = []
    for (key, m), g in delta.groupby(["method_key", "metric"]):
        ds.append({"method_key": key, "method": DISPLAY[key], "metric": m,
                   "mean_delta": float(g.delta_baseline_minus_m4.mean()),
                   "sd_delta": float(g.delta_baseline_minus_m4.std(ddof=1))})
    pd.DataFrame(ds).to_csv(out / "E10_original_vs_m4_summary.csv", index=False)

    audit["all_40_runs_complete"] = True
    audit["bootstrap"] = {"replicates": BOOT_B, "seed": BOOT_SEED, "cluster": "paper_uid"}
    audit["summary_csv_sha256"] = sha256_file(out / "E10_original_summary.csv")
    audit["per_seed_csv_sha256"] = sha256_file(out / "E10_original_per_seed.csv")
    (out / "E10_original_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("E10_ORIGINAL_EVALUATE_OK", len(per), "runs", len(summary), "summary rows", flush=True)


if __name__ == "__main__":
    main()
