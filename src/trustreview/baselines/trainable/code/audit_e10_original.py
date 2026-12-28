#!/usr/bin/env python3
# Independent local audit of the completed E10 original-dataset baselines.
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


CODE = Path(__file__).resolve().parent
E10 = CODE.parent
ORIG = E10 / "original"
RESULTS = ORIG / "results"
RUNS = ORIG / "runs"
REPO = CODE.parents[3]
SPLIT = REPO / 'Paper revision' / 'Stage 1' / "E1" / "data" / "e1_split.csv"
M4 = REPO / 'Paper revision' / 'Stage 1' / "E4" / "results" / "E4_per_seed.csv"
METHODS = ["fame", "dmgi", "gcn", "gat", "bphgnn", "mecch", "dcmgnn", "sbert"]
METRICS = ["accuracy", "macro_f1", "micro_f1", "auroc", "precision", "recall", "fpr"]
COUNTS = ["n", "n_pos", "n_neg", "tn", "fp", "fn", "tp"]
MAIN = ["accuracy", "macro_f1", "auroc"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    meta = json.loads((ORIG / "data_meta" / "original_fixed_meta.json").read_text(encoding="utf-8"))
    assert (meta["context"], meta["protocol"]) == ("original_fixed", "original")
    assert meta["n_papers"] == 2896 and meta["n_reviews"] == 13747
    assert meta["masks"] == {"train": 9629, "val": 2051, "test": 2067}
    split = pd.read_csv(SPLIT)
    test = split[split["split"] == "test"].sort_values("row_id").reset_index(drop=True)
    expected_uid = ["S%d" % int(i) for i in test.row_id]
    expected_y = test["label"].to_numpy(np.int64)
    expected_paper = dict(zip(expected_uid, test["Paper_id"].astype(str)))
    assert len(expected_uid) == 2067 and int(expected_y.sum()) == 992
    per = pd.read_csv(RESULTS / "E10_original_per_seed.csv")
    summary = pd.read_csv(RESULTS / "E10_original_summary.csv")
    wide = pd.read_csv(RESULTS / "E10_original_main_table_wide.csv")
    assert len(per) == 40 and len(summary) == 56 and len(wide) == 8
    audit = {"state": "complete", "runs_checked": 0, "context": "original_fixed",
             "protocol": "original", "max_abs_metric_delta": 0.0,
             "config_variation": {}, "rows": []}
    configs = {}
    for method in METHODS:
        configs[method] = []
        for seed in range(5):
            rd = RUNS / method / "original_fixed" / "original" / f"seed{seed}"
            assert (rd / "result.json").exists() and (rd / "complete.json").exists()
            rec = json.loads((rd / "result.json").read_text(encoding="utf-8"))
            assert rec["method"] == method and rec["context"] == "original_fixed" and rec["protocol"] == "original"
            assert int(rec["seed"]) == seed and int(rec["test_n"]) == 2067 and int(rec["test_pos"]) == 992
            assert rec["graph_sha256"] == meta["graph_sha256"]
            cfg = dict(rec.get("config", {}))
            cfg.pop("seed", None)
            if method in ("bphgnn", "mecch", "dcmgnn"):
                cfg = dict(cfg)
                cfg.pop("seed", None)
                cfg.pop("graph_sha256", None)
                cfg.pop("graph_meta_sha256", None)
                cfg.pop("embedding_digest", None)
                cfg.pop("graph_cache_sha256", None)
            if method == "sbert":
                cfg = dict(cfg)
                cfg.pop("seed", None)
                cfg.pop("embedding_digest", None)
                cfg.pop("graph_sha256", None)
                cfg.pop("graph_meta_sha256", None)
            if method == "fame":
                cfg = dict(cfg)
                cfg.pop("seed", None)
            configs[method].append(json.dumps(cfg, ensure_ascii=False, sort_keys=True))
            z = np.load(rd / "test_predictions.npz", allow_pickle=True)
            assert {"review_uid", "logits", "prob", "label"}.issubset(set(z.files))
            uid = z["review_uid"].astype(str)
            assert uid.tolist() == expected_uid
            y = z["label"].astype(np.int64)
            assert np.array_equal(y, expected_y)
            logits = z["logits"].astype(np.float64)
            prob = z["prob"].astype(np.float64)
            assert logits.shape == (2067, 2) and prob.shape == (2067, 2)
            assert np.isfinite(logits).all() and np.isfinite(prob).all()
            pcalc = np.exp(logits - logits.max(axis=1, keepdims=True))
            pcalc = pcalc / pcalc.sum(axis=1, keepdims=True)
            assert np.max(np.abs(pcalc - prob)) < 2e-6
            pred = np.argmax(logits, axis=1)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            calc = {
                "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
                "micro_f1": f1_score(y, pred, average="micro"), "auroc": roc_auc_score(y, pcalc[:, 1]),
                "precision": precision_score(y, pred, zero_division=0),
                "recall": recall_score(y, pred, zero_division=0), "fpr": fp / (fp + tn),
                "n": len(y), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            }
            for k, v in calc.items():
                delta = abs(float(rec["test"][k]) - float(v))
                audit["max_abs_metric_delta"] = max(audit["max_abs_metric_delta"], delta)
                assert delta < 1e-10, (method, seed, k, rec["test"][k], v)
            row = per[(per.method_key == method) & (per.seed == seed)].iloc[0]
            for k in METRICS + COUNTS:
                assert abs(float(row[k]) - float(calc[k])) < 1e-10, (method, seed, k, row[k], calc[k])
            audit["rows"].append({"method_key": method, "seed": seed, "tp": int(tp), "fp": int(fp),
                                   "fn": int(fn), "tn": int(tn), "macro_f1": float(calc["macro_f1"]),
                                   "auroc": float(calc["auroc"])})
            audit["runs_checked"] += 1
        unique = set(configs[method])
        audit["config_variation"][method] = len(unique)
        # GAT varies seed only in seed_everything; its captured result config must otherwise be identical.
    for r in summary.itertuples():
        g = per[per.method_key == r.method_key][r.metric].to_numpy(float)
        assert abs(g.mean() - r.mean) < 1e-12 and abs(g.std(ddof=1) - r.sd) < 1e-12
    for r in wide.itertuples():
        for m in MAIN:
            rr = summary[(summary.method_key == r.method_key) & (summary.metric == m)].iloc[0]
            assert abs(float(rr["mean"]) - float(getattr(r, m + "_mean"))) < 1e-12
            assert abs(float(rr["sd"]) - float(getattr(r, m + "_sd"))) < 1e-12
            assert abs(float(rr["ci_low"]) - float(getattr(r, m + "_ci_low"))) < 1e-12
            assert abs(float(rr["ci_high"]) - float(getattr(r, m + "_ci_high"))) < 1e-12
    boot = np.load(RESULTS / "E10_original_bootstrap_values.npz")
    for r in summary.itertuples():
        v = boot[f"{r.method_key}__{r.metric}"]
        assert v.shape == (1000,) and np.isfinite(v).all()
        assert abs(float(v.mean()) - r.boot_mean) < 1e-12
        assert abs(float(np.percentile(v, 2.5)) - r.ci_low) < 1e-12
        assert abs(float(np.percentile(v, 97.5)) - r.ci_high) < 1e-12
    ref = pd.read_csv(M4)
    ref = ref[(ref["group"] == "M4|2t") & (ref.seed.isin(range(5)))].sort_values("seed")
    delta = pd.read_csv(RESULTS / "E10_original_vs_m4_per_seed.csv")
    assert len(delta) == 8 * 3 * 5
    for r in delta.itertuples():
        y0 = float(per[per.method_key == r.method_key][r.metric].iloc[r.seed])
        m0 = float(ref[ref.seed == r.seed][r.metric].iloc[0])
        assert abs(float(r.delta_baseline_minus_m4) - (y0 - m0)) < 1e-12
    # Shortcut to expose actual count distribution for the report.
    audit["degenerate_counts"] = {
        method: {
            "all_predict_zero": int(all(r["tp"] == 0 and r["fp"] == 0 for r in audit["rows"] if r["method_key"] == method)),
            "seed_macro_f1": [r["macro_f1"] for r in audit["rows"] if r["method_key"] == method],
        } for method in METHODS
    }
    (RESULTS / "E10_original_independent_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("E10_ORIGINAL_INDEPENDENT_AUDIT_OK", audit["runs_checked"], "max_delta", audit["max_abs_metric_delta"])
    print("config_variation", audit["config_variation"])


if __name__ == "__main__":
    main()
