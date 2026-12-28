#!/usr/bin/env python3
import csv
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

E6 = Path(__file__).resolve().parents[1]
PAPER = E6.parent
REPO = PAPER.parents[1]
RESULTS = E6 / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
TZ = timezone(timedelta(hours=8))
sys.path.insert(0, str(PAPER))
import baseline_common as bc

MANIFEST = RESULTS / "E6_type_manifest.csv"
WEIGHTS = PAPER / "E2/results/bootstrap_test_weights.npz"
E4_REUSE = PAPER / "E4/results/E4_reuse_audit.json"
E4_PER_SEED = PAPER / "E4/results/E4_per_seed.csv"
E1_METRICS = PAPER / "E1/results/test_metrics_per_seed.csv"
TYPE_ORDER = ["Human-real", "LLM-real", "LLM-fake", "Spliced"]
FAKE_TYPES = ["LLM-fake", "Spliced"]
NEG_DEFS = ["all_label0", "human_real_only"]
METRICS = ["macro_f1", "accuracy", "auroc", "precision", "recall", "fpr", "balanced_accuracy"]

MODELS = {
    "m4_2t": {"display": "M4", "family": "graph_main", "source": "E4 reuse audit"},
    "deberta_v3_large": {"display": "DeBERTa-v3-large", "family": "text_only_baseline", "source": "E1"},
    "roberta_large": {"display": "RoBERTa-large", "family": "text_only_baseline", "source": "E1"},
}
SCOPES = [
    {"scope_id": "primary_m4_10seed", "model_id": "m4_2t", "scope_role": "primary_main",
     "seeds": list(range(10)), "seed_set": "0-9", "n_seeds": 10},
    {"scope_id": "secondary_m4_seed0_4", "model_id": "m4_2t", "scope_role": "secondary_descriptive",
     "seeds": list(range(5)), "seed_set": "0-4", "n_seeds": 5},
    {"scope_id": "secondary_deberta_v3_large_seed0_4", "model_id": "deberta_v3_large", "scope_role": "secondary_descriptive",
     "seeds": list(range(5)), "seed_set": "0-4", "n_seeds": 5},
    {"scope_id": "secondary_roberta_large_seed0_4", "model_id": "roberta_large", "scope_role": "secondary_descriptive",
     "seeds": list(range(5)), "seed_set": "0-4", "n_seeds": 5},
]

L1_PER_SEED_FIELDS = [
    "model_id", "model_display_name", "model_family", "seed", "type_name", "n_reviews", "n_papers",
    "pred_fake_count", "pred_true_count", "pred_fake_rate", "type_accuracy", "rate_name", "rate_definition",
    "tp", "fn", "fp", "tn", "fake_score_mean", "fake_score_std", "fake_score_q10", "fake_score_q25",
    "fake_score_median", "fake_score_q75", "fake_score_q90", "in_primary_m4_10seed", "in_secondary_comparison",
]
L1_SUMMARY_FIELDS = [
    "scope_id", "scope_role", "model_id", "model_display_name", "model_family", "seed_set", "n_seeds",
    "type_name", "n_reviews", "n_papers", "rate_name", "rate_definition", "threshold", "decision_rule",
    "pred_fake_rate_mean", "pred_fake_rate_sample_std", "pred_fake_rate_ci_low", "pred_fake_rate_ci_high",
    "pred_fake_rate_valid_replicates", "type_accuracy_mean", "type_accuracy_sample_std",
    "type_accuracy_ci_low", "type_accuracy_ci_high", "type_accuracy_valid_replicates",
    "pred_fake_count_mean", "pred_fake_count_sample_std", "fake_score_q10_mean", "fake_score_q25_mean",
    "fake_score_median_mean", "fake_score_q75_mean", "fake_score_q90_mean",
]
L2_PER_SEED_FIELDS = [
    "model_id", "model_display_name", "model_family", "seed", "subtype", "positive_definition",
    "negative_definition", "n_pos", "n_neg", "n_pos_papers", "n_neg_papers", "threshold", "decision_rule",
    "tp", "fn", "fp", "tn", "macro_f1", "accuracy", "auroc", "precision", "recall", "fpr",
    "balanced_accuracy", "in_primary_m4_10seed", "in_secondary_comparison",
]
L2_SUMMARY_FIELDS = [
    "scope_id", "scope_role", "model_id", "model_display_name", "model_family", "seed_set", "n_seeds",
    "subtype", "positive_definition", "negative_definition", "n_pos", "n_neg", "n_pos_papers", "n_neg_papers",
    "threshold", "decision_rule",
]
for _m in METRICS:
    L2_SUMMARY_FIELDS += ["{}_{}".format(_m, s) for s in ("mean", "sample_std", "ci_low", "ci_high", "valid_replicates")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def convert(x):
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def observed_binary(y, pred, score):
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    out = {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
           "accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")),
           "auroc": float(roc_auc_score(y, score))}
    out["precision"] = tp / (tp + fp) if tp + fp else float("nan")
    out["recall"] = tp / (tp + fn) if tp + fn else float("nan")
    out["fpr"] = fp / (fp + tn) if fp + tn else float("nan")
    tpr = out["recall"]
    tnr = tn / (tn + fp) if tn + fp else float("nan")
    out["balanced_accuracy"] = 0.5 * (tpr + tnr)
    return out


def boot_binary(y, pred, score, W):
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    assert np.array_equal(pred, (score >= 0.5).astype(np.int64))
    b3 = bc.bootstrap_single(y.tolist(), score.tolist(), 0.5, W)
    out = {k: np.asarray(v, dtype=np.float64) for k, v in b3.items()}
    yb = y.astype(bool)
    pb = pred.astype(bool)
    W = W.astype(np.float64)
    tp = W[:, yb & pb].sum(axis=1)
    fn = W[:, yb & ~pb].sum(axis=1)
    fp = W[:, ~yb & pb].sum(axis=1)
    tn = W[:, ~yb & ~pb].sum(axis=1)

    def ratio(a, b):
        out = np.full(a.shape, np.nan, dtype=np.float64)
        np.divide(a, b, out=out, where=b != 0)
        return out

    out["precision"] = ratio(tp, tp + fp)
    out["recall"] = ratio(tp, tp + fn)
    out["fpr"] = ratio(fp, fp + tn)
    tnr = ratio(tn, tn + fp)
    out["balanced_accuracy"] = 0.5 * (out["recall"] + tnr)
    return out


def qnone(x):
    return [float(v) for v in np.quantile(x, [0.10, 0.25, 0.50, 0.75, 0.90])]


def load_records(manifest, W):
    rowids = manifest["row_id"].to_numpy(np.int64)
    y = manifest["label"].to_numpy(np.int64)
    audit = json.loads(E4_REUSE.read_text(encoding="utf-8"))
    e4ps = pd.read_csv(E4_PER_SEED)
    recs = []
    for seed in range(10):
        asset = audit["assets"]["M4_2t"][str(seed)]
        zpath = Path(asset["test_predictions"])
        assert sha256(zpath) == asset["test_predictions_sha256"]
        z = np.load(zpath)
        assert np.array_equal(z["node_id"].astype(np.int64), rowids)
        assert np.array_equal(z["label"].astype(np.int64), y)
        prob = z["prob"].astype(np.float64)
        pred = prob.argmax(axis=1).astype(np.int64)
        score = prob[:, 1]
        assert np.array_equal(pred, (score >= 0.5).astype(np.int64))
        got = observed_binary(y, pred, score)
        row = e4ps[(e4ps["group"] == "M4|2t") & (e4ps["seed"] == seed)].iloc[0]
        for m in ("macro_f1", "accuracy", "auroc"):
            assert abs(float(got[m]) - float(row[m])) <= 1e-12, (m, got[m], row[m])
        rec = {"model_id": "m4_2t", "seed": seed, "y": y.copy(), "pred": pred, "score": score,
               "family": MODELS["m4_2t"]["family"]}
        recs.append(rec)

    e1 = pd.read_csv(E1_METRICS)
    for model_key in ["deberta_v3_large", "roberta_large"]:
        for seed in range(5):
            row = e1[(e1["model"] == model_key) & (e1["seed"] == seed)].iloc[0]
            pth = PAPER / "E1/results/test_predictions" / "{}__seed-{}.csv".format(model_key, seed)
            assert sha256(pth) == row["test_predictions_sha256"]
            p = pd.read_csv(pth)
            assert len(p) == 2067 and p["row_id"].is_unique
            p = p.set_index("row_id").loc[rowids].reset_index()
            assert np.array_equal(p["label"].astype(np.int64).to_numpy(), y)
            score = p["prob_fake"].to_numpy(np.float64)
            pred = p["pred"].to_numpy(np.int64)
            assert np.array_equal(pred, (score >= 0.5).astype(np.int64))
            got = observed_binary(y, pred, score)
            for m in ("macro_f1", "accuracy", "auroc"):
                assert abs(float(got[m]) - float(row[m])) <= 1e-12, (model_key, seed, m, got[m], row[m])
            rec = {"model_id": model_key, "seed": seed, "y": y.copy(), "pred": pred, "score": score,
                   "family": MODELS[model_key]["family"]}
            recs.append(rec)
    assert len(recs) == 20
    return recs


def main():
    manifest = pd.read_csv(MANIFEST)
    weights_npz = np.load(WEIGHTS, allow_pickle=False)
    W = weights_npz["weights"].astype(np.float64)
    assert np.array_equal(weights_npz["row_ids"].astype(np.int64), manifest["row_id"].to_numpy(np.int64))
    assert W.shape == (1000, 2067)
    records = load_records(manifest, W)
    rec_map = {(r["model_id"], r["seed"]): r for r in records}
    type_mask = {t: (manifest["type_name"].to_numpy() == t) for t in TYPE_ORDER}
    type_n = {t: int(type_mask[t].sum()) for t in TYPE_ORDER}
    type_p = {t: int(manifest.loc[type_mask[t], "Paper_id"].nunique()) for t in TYPE_ORDER}

    l1_per = []
    l2_per = []
    boot_l1 = {}
    boot_l2 = {}
    for r in records:
        mid = r["model_id"]
        seed = r["seed"]
        md = MODELS[mid]
        primary = mid == "m4_2t"
        secondary = (mid == "m4_2t" and seed <= 4) or mid in ("deberta_v3_large", "roberta_large")
        for t in TYPE_ORDER:
            mask = type_mask[t]
            yy = r["y"][mask]
            pp = r["pred"][mask]
            ss = r["score"][mask]
            n = int(mask.sum())
            fake_count = int(pp.sum())
            true_count = n - fake_count
            rate = fake_count / n
            acc = int(np.sum(pp == yy)) / n
            is_fake = t in FAKE_TYPES
            row = {
                "model_id": mid, "model_display_name": md["display"], "model_family": md["family"], "seed": seed,
                "type_name": t, "n_reviews": n, "n_papers": type_p[t], "pred_fake_count": fake_count,
                "pred_true_count": true_count, "pred_fake_rate": float(rate), "type_accuracy": float(acc),
                "rate_name": "detection_rate" if is_fake else "false_positive_rate",
                "rate_definition": "TP/(TP+FN)=P(pred_fake=1 | label=1)" if is_fake else "FP/(FP+TN)=P(pred_fake=1 | label=0)",
                "tp": fake_count if is_fake else 0, "fn": true_count if is_fake else 0,
                "fp": fake_count if not is_fake else 0, "tn": true_count if not is_fake else 0,
                "fake_score_mean": float(ss.mean()), "fake_score_std": float(ss.std(ddof=1)),
                "in_primary_m4_10seed": "true" if primary else "false",
                "in_secondary_comparison": "true" if secondary else "false",
            }
            q = qnone(ss)
            for qname, val in zip(("fake_score_q10", "fake_score_q25", "fake_score_median", "fake_score_q75", "fake_score_q90"), q):
                row[qname] = val
            l1_per.append(row)
            Ws = W[:, mask]
            b_rate = Ws[:, pp.astype(bool)].sum(axis=1) / Ws.sum(axis=1)
            b_acc = Ws[:, (pp == yy)].sum(axis=1) / Ws.sum(axis=1)
            boot_l1[(mid, seed, t)] = {"pred_fake_rate": b_rate, "type_accuracy": b_acc}

        for subtype in FAKE_TYPES:
            for negdef in NEG_DEFS:
                pos = type_mask[subtype]
                neg = (r["y"] == 0) if negdef == "all_label0" else type_mask["Human-real"]
                mask = pos | neg
                yy = (pos[mask]).astype(np.int64)
                pp = r["pred"][mask]
                ss = r["score"][mask]
                got = observed_binary(yy, pp, ss)
                row = {
                    "model_id": mid, "model_display_name": md["display"], "model_family": md["family"], "seed": seed,
                    "subtype": subtype, "positive_definition": "type_name=={}".format(subtype),
                    "negative_definition": negdef, "n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
                    "n_pos_papers": int(manifest.loc[pos, "Paper_id"].nunique()),
                    "n_neg_papers": int(manifest.loc[neg, "Paper_id"].nunique()),
                    "threshold": 0.5, "decision_rule": "argmax",
                    "in_primary_m4_10seed": "true" if primary else "false",
                    "in_secondary_comparison": "true" if secondary else "false",
                }
                for m in ("tp", "fn", "fp", "tn") + tuple(METRICS):
                    row[m] = convert(got[m])
                l2_per.append(row)
                boot_l2[(mid, seed, subtype, negdef)] = boot_binary(yy, pp, ss, W[:, mask])

    write_csv(RESULTS / "E6_type_breakdown_per_seed.csv", l1_per, L1_PER_SEED_FIELDS)
    write_csv(RESULTS / "E6_subtype_vs_real_per_seed.csv", l2_per, L2_PER_SEED_FIELDS)

    # Summaries by analysis scope. A scope averages per-seed metric first, then across seeds per replicate.
    l1_sum = []
    l2_sum = []
    boot_out = {}
    for scope in SCOPES:
        sid = scope["scope_id"]
        mid = scope["model_id"]
        md = MODELS[mid]
        seeds = scope["seeds"]

        for t in TYPE_ORDER:
            raw = [x for x in l1_per if x["model_id"] == mid and x["seed"] in seeds and x["type_name"] == t]
            assert len(raw) == scope["n_seeds"]
            brate = np.mean([boot_l1[(mid, s, t)]["pred_fake_rate"] for s in seeds], axis=0)
            bacc = np.mean([boot_l1[(mid, s, t)]["type_accuracy"] for s in seeds], axis=0)
            row = {
                "scope_id": sid, "scope_role": scope["scope_role"], "model_id": mid,
                "model_display_name": md["display"], "model_family": md["family"], "seed_set": scope["seed_set"],
                "n_seeds": scope["n_seeds"], "type_name": t, "n_reviews": type_n[t], "n_papers": type_p[t],
                "rate_name": raw[0]["rate_name"], "rate_definition": raw[0]["rate_definition"],
                "threshold": 0.5, "decision_rule": "argmax",
            }
            for metric, values, bootarr in [
                ("pred_fake_rate", [x["pred_fake_rate"] for x in raw], brate),
                ("type_accuracy", [x["type_accuracy"] for x in raw], bacc),
            ]:
                row[metric + "_mean"] = float(np.mean(values))
                row[metric + "_sample_std"] = float(np.std(values, ddof=1))
                valid = bootarr[np.isfinite(bootarr)]
                lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (float("nan"), float("nan"))
                row[metric + "_ci_low"] = float(lo)
                row[metric + "_ci_high"] = float(hi)
                row[metric + "_valid_replicates"] = int(len(valid))
            row["pred_fake_count_mean"] = float(np.mean([x["pred_fake_count"] for x in raw]))
            row["pred_fake_count_sample_std"] = float(np.std([x["pred_fake_count"] for x in raw], ddof=1))
            for k in ("q10", "q25", "median", "q75", "q90"):
                row["fake_score_{}_mean".format(k)] = float(np.mean([x["fake_score_" + k] for x in raw]))
            l1_sum.append(row)
            boot_out["l1__{}__{}__pred_fake_rate".format(sid, t.replace("-", "_"))] = brate
            boot_out["l1__{}__{}__type_accuracy".format(sid, t.replace("-", "_"))] = bacc

        for subtype in FAKE_TYPES:
            for negdef in NEG_DEFS:
                raw = [x for x in l2_per if x["model_id"] == mid and x["seed"] in seeds
                       and x["subtype"] == subtype and x["negative_definition"] == negdef]
                assert len(raw) == scope["n_seeds"]
                row = {
                    "scope_id": sid, "scope_role": scope["scope_role"], "model_id": mid,
                    "model_display_name": md["display"], "model_family": md["family"], "seed_set": scope["seed_set"],
                    "n_seeds": scope["n_seeds"], "subtype": subtype,
                    "positive_definition": "type_name=={}".format(subtype), "negative_definition": negdef,
                    "n_pos": raw[0]["n_pos"], "n_neg": raw[0]["n_neg"],
                    "n_pos_papers": raw[0]["n_pos_papers"], "n_neg_papers": raw[0]["n_neg_papers"],
                    "threshold": 0.5, "decision_rule": "argmax",
                }
                for metric in METRICS:
                    bootarr = np.mean([boot_l2[(mid, s, subtype, negdef)][metric] for s in seeds], axis=0)
                    vals = [x[metric] for x in raw]
                    row[metric + "_mean"] = float(np.mean(vals))
                    row[metric + "_sample_std"] = float(np.std(vals, ddof=1))
                    valid = bootarr[np.isfinite(bootarr)]
                    lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (float("nan"), float("nan"))
                    row[metric + "_ci_low"] = float(lo)
                    row[metric + "_ci_high"] = float(hi)
                    row[metric + "_valid_replicates"] = int(len(valid))
                    boot_out["l2__{}__{}__{}__{}".format(sid, subtype.replace("-", "_"), negdef, metric)] = bootarr
                l2_sum.append(row)

    write_csv(RESULTS / "E6_type_breakdown_summary.csv", l1_sum, L1_SUMMARY_FIELDS)
    write_csv(RESULTS / "E6_subtype_vs_real_summary.csv", l2_sum, L2_SUMMARY_FIELDS)
    np.savez_compressed(RESULTS / "E6_bootstrap_values.npz", **boot_out)
    meta = {
        "generated_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "weights_file": str(WEIGHTS.relative_to(REPO)).replace("\\", "/"), "weights_sha256": sha256(WEIGHTS),
        "bootstrap_reps": 1000, "bootstrap_seed": 20261216,
        "scopes": [{"scope_id": s["scope_id"], "scope_role": s["scope_role"], "model_id": s["model_id"],
                    "seeds": s["seeds"], "n_seeds": s["n_seeds"]} for s in SCOPES],
        "rows": {"type_breakdown_per_seed": len(l1_per), "type_breakdown_summary": len(l1_sum),
                 "subtype_vs_real_per_seed": len(l2_per), "subtype_vs_real_summary": len(l2_sum)},
        "note": "Bootstrap percentile intervals average per-seed weighted metrics within each scope per replicate. No model superiority tests were performed.",
    }
    (RESULTS / "E6_evaluation_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E6_EVALUATION_WRITTEN", json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
