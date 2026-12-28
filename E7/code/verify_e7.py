#!/usr/bin/env python3
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


E7_ROOT = Path(__file__).resolve().parents[1]
RESULTS = E7_ROOT / "results"
BOOTSTRAP_SEED = 20261216
BOOTSTRAP_REPS = 1000
THRESHOLD = 0.5
METRICS = ["auroc", "accuracy", "macro_f1", "precision", "recall", "fpr", "balanced_accuracy"]
TZ = timezone(timedelta(hours=8))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def recompute_metrics(y, score):
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    pred = (score >= THRESHOLD).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1p = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    f1n = 2 * tn / (2 * tn + fn + fp) if 2 * tn + fn + fp else 0.0
    return {"n": len(y), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
            "predicted_positive": int(pred.sum()), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "auroc": float(roc_auc_score(y, score)), "accuracy": float((tp + tn) / len(y)),
            "macro_f1": float((f1p + f1n) / 2), "precision": float(prec), "recall": float(rec),
            "fpr": float(fpr), "balanced_accuracy": float(0.5 * (rec + (tn / (tn + fp))))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--texts", default=str(E7_ROOT / "work" / "E7_external_texts.jsonl"))
    ap.add_argument("--out", default=str(RESULTS / "E7_final_audit.json"))
    args = ap.parse_args()
    r = Path(args.results)
    checks = []

    def add(name, passed, **detail):
        item = {"check": name, "passed": bool(passed)}
        item.update(detail)
        checks.append(item)
        if not passed:
            print("FAIL", json.dumps(item, ensure_ascii=False), flush=True)

    def close(a, b, tol=1e-12):
        return bool(abs(float(a) - float(b)) <= tol)

    required = ["E7_external_manifest.csv", "E7_source_snapshot.json", "E7_preflight_original.json",
                "E7_original_m4_reproduction.json", "E7_external_graph_audit.json", "E7_external_features.csv",
                "E7_external_m4_predictions.npz", "E7_m4_external_inference_audit.json",
                "E7_external_e1_predictions.npz", "E7_e1_external_inference_audit.json",
                "E7_external_per_seed.csv", "E7_external_summary.csv", "E7_bootstrap_weights.npz",
                "E7_bootstrap_values.npz", "E7_trivial_baselines.json", "E7_sensitivity_ge2_per_seed.csv",
                "E7_sensitivity_ge2_summary.csv", "E7_robustness_defect_burden_per_seed.csv",
                "E7_robustness_defect_burden_summary.csv", "E7_robustness_burden_distribution.csv",
                "E7_robustness_within_paper_per_seed.csv", "E7_robustness_within_paper_summary.csv",
                "E7_robustness_label_composition.csv", "E7_decision_composition.csv",
                "E7_robustness_strata.csv", "E7_within_paper_bootstrap.npz", "E7_analysis.json"]
    missing = [n for n in required if not (r / n).exists()]
    add("required_outputs_exist", not missing, missing=missing)

    manifest = pd.read_csv(r / "E7_external_manifest.csv")
    snapshot = json.loads((r / "E7_source_snapshot.json").read_text(encoding="utf-8"))
    add("source_snapshot_counts", snapshot["source_rows"] == 100 and snapshot["papers"] == 100 and
        snapshot["review_rows"] == 380 and snapshot["review_level_counts"] ==
        {"total": 380, "expert_deficient": 272, "not_flagged": 108} and
        snapshot["segment_counts"] == {"total": 11376, "No": 712, "Yes": 10664})
    add("manifest_sha_matches_snapshot", snapshot["manifest_sha256"] == sha256_file(r / "E7_external_manifest.csv"))
    add("manifest_source_sha", snapshot["source_sha256"] ==
        "adc097aa8405738969b61749b55078f5574490e9e2efb9f50955ed78cfe33353")
    add("manifest_rows_counts", len(manifest) == 380 and manifest.paper_uid.nunique() == 100 and
        int(manifest.expert_label.sum()) == 272 and int((manifest.expert_label == 0).sum()) == 108)
    add("manifest_labels_and_segments", int(manifest.n_segments.sum()) == 11376 and
        int(manifest.n_no_segments.sum()) == 712 and
        bool((manifest.expert_label == (manifest.n_no_segments > 0).astype(int)).all()) and
        bool((manifest.n_no_segments == manifest.n_no_segments.astype(int)).all()))
    add("manifest_no_distribution", manifest.n_no_segments.value_counts().to_dict() ==
        {0: 108, 1: 99, 2: 65, 3: 40, 4: 33, 5: 10, 6: 13, 7: 4, 8: 3, 9: 2, 10: 2, 13: 1})
    add("manifest_review_counts", manifest.groupby("paper_uid").size().value_counts().to_dict() == {4: 72, 3: 24, 5: 4})
    raw_path = E7_ROOT / "inputs" / "ReviewCritique.jsonl"
    add("source_raw_sha256", raw_path.exists() and sha256_file(raw_path) == snapshot["source_sha256"])

    pre = json.loads((r / "E7_preflight_original.json").read_text(encoding="utf-8"))
    add("original_feature_preflight_passed", bool(pre["all_passed"]))
    add("original_feature_exact", all(x.get("passed") and x.get("max_abs_diff", 0.0) == 0 for x in pre["checks"]))
    add("original_feature_shapes", pre["masks_equal_split"] == {"train": True, "val": True, "test": True} and
        pre["n_rows"] == 13747 and pre["n_papers"] == 2896)
    rep = json.loads((r / "E7_original_m4_reproduction.json").read_text(encoding="utf-8"))
    add("m4_original_reproduction_all_passed", bool(rep["all_passed"]) and len(rep["seeds"]) == 10)
    add("m4_original_reproduction_exact", all(x["node_id_order_equal"] and x["argmax_mismatch"] == 0 and
        x["max_abs_logits"] == 0 and x["max_abs_prob"] == 0 and x["n_test"] == 2067 for x in rep["seeds"]))
    graph = json.loads((r / "E7_external_graph_audit.json").read_text(encoding="utf-8"))
    add("external_graph_audit", graph["n_papers"] == 100 and graph["n_reviews"] == 380 and graph["n_edges"] == 760 and
        graph["external_tfidf_vocab_size"] == 5000 and graph["external_tfidf_empty_paper_rows"] == 0 and
        graph["external_tfidf_empty_review_rows"] == 0 and graph["n_claims_total"] == 9362)
    add("external_graph_file_hash", sha256_file(graph["graph_path"]) == graph["graph_sha256"])
    add("external_features_file_hash", sha256_file(graph["feature_npz_path"]) == graph["feature_npz_sha256"])

    y = manifest.expert_label.to_numpy(np.int64)
    m4 = np.load(r / "E7_external_m4_predictions.npz", allow_pickle=False)
    e1 = np.load(r / "E7_external_e1_predictions.npz", allow_pickle=False)
    add("prediction_npz_load_without_pickle", True)
    add("m4_prediction_shapes", m4["logits"].shape == (10, 380, 2) and m4["prob"].shape == (10, 380, 2) and
        np.array_equal(m4["labels"], y) and np.array_equal(m4["node_id"], np.arange(380)))
    add("e1_prediction_shapes", e1["deberta_v3_large_logits"].shape == (5, 380, 2) and
        e1["roberta_large_logits"].shape == (5, 380, 2) and
        e1["deberta_v3_large_prob"].shape == (5, 380) and e1["roberta_large_prob"].shape == (5, 380) and
        np.array_equal(e1["labels"], y) and e1["review_uid"].dtype.kind == "U")
    add("predictions_finite", bool(np.isfinite(m4["logits"]).all() and np.isfinite(m4["prob"]).all() and
        np.isfinite(e1["deberta_v3_large_logits"]).all() and np.isfinite(e1["roberta_large_logits"]).all()))
    add("m4_probabilities_sum", bool(np.allclose(m4["prob"].sum(axis=2), 1.0, atol=2e-7)))
    def softmax_positive(logits):
        m = logits.max(axis=2, keepdims=True)
        exp = np.exp(logits - m)
        return exp[:, :, 1] / exp.sum(axis=2)
    add("e1_probabilities_match_logits", bool(np.allclose(softmax_positive(e1["deberta_v3_large_logits"]),
        e1["deberta_v3_large_prob"], atol=2e-7) and np.allclose(softmax_positive(e1["roberta_large_logits"]),
        e1["roberta_large_prob"], atol=2e-7)))

    scores = {"M4": m4["prob"][:, :, 1].astype(np.float64),
              "E1_DeBERTa_v3_large": e1["deberta_v3_large_prob"].astype(np.float64),
              "E1_RoBERTa_large": e1["roberta_large_prob"].astype(np.float64)}
    groups = {"M4_10seed": ("M4", np.arange(10)), "M4_seed0_4": ("M4", np.arange(5)),
              "E1_DeBERTa_v3_large_5seed": ("E1_DeBERTa_v3_large", np.arange(5)),
              "E1_RoBERTa_large_5seed": ("E1_RoBERTa_large", np.arange(5))}
    ps = pd.read_csv(r / "E7_external_per_seed.csv")
    add("per_seed_rows", len(ps) == 20 and list(ps.model_group.value_counts().sort_index().values) == [5, 5, 10])
    max_metric_diff = 0.0
    for _, row in ps.iterrows():
        sc = scores[row.model_key][int(row.seed)]
        m = recompute_metrics(y, sc)
        for k in METRICS:
            max_metric_diff = max(max_metric_diff, abs(float(row[k]) - m[k]))
    add("per_seed_metrics_recomputed", max_metric_diff <= 1e-12, max_abs_diff=max_metric_diff)

    summ = pd.read_csv(r / "E7_external_summary.csv")
    bvals = np.load(r / "E7_bootstrap_values.npz", allow_pickle=False)
    max_summary_diff = 0.0
    ci_diff = 0.0
    valid_ok = True
    for _, row in summ.iterrows():
        gid = row.model_group
        mk, idx = groups[gid]
        for k in METRICS:
            vals = np.asarray([recompute_metrics(y, scores[mk][i])[k] for i in idx], dtype=np.float64)
            max_summary_diff = max(max_summary_diff, abs(float(row[k + "_mean"]) - vals.mean()),
                                   abs(float(row[k + "_sd"]) - vals.std(ddof=1)))
        boot = bvals[gid + "_auroc"]
        valid = np.all(np.isfinite(boot), axis=0)
        avg = boot[:, valid].mean(axis=0)
        lo, hi = np.quantile(avg, [0.025, 0.975])
        ci_diff = max(ci_diff, abs(float(row.auroc_ci_low) - lo), abs(float(row.auroc_ci_high) - hi))
        valid_ok = valid_ok and int(valid.sum()) == 1000 == int(row.auroc_valid_replicates)
    add("summary_means_sd_recomputed", np.isfinite(max_summary_diff) and max_summary_diff <= 1e-12,
        max_abs_diff=max_summary_diff)
    add("bootstrap_ci_recomputed_from_saved_replicates", ci_diff <= 1e-12 and valid_ok, max_abs_diff=ci_diff)

    w = np.load(r / "E7_bootstrap_weights.npz", allow_pickle=False)
    papers = sorted(manifest.paper_uid.astype(str).unique().tolist())
    pindex = {p: i for i, p in enumerate(papers)}
    rowpaper = np.asarray([pindex[p] for p in manifest.paper_uid.astype(str)], dtype=np.int64)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    draws = rng.randint(0, len(papers), size=(BOOTSTRAP_REPS, len(papers)))
    mult = np.zeros((BOOTSTRAP_REPS, len(papers)), dtype=np.uint16)
    for b in range(BOOTSTRAP_REPS):
        np.add.at(mult[b], draws[b], 1)
    add("bootstrap_weights_reproduced", np.array_equal(w["weights"], mult[:, rowpaper].astype(np.int32)) and
        int(w["seed"]) == BOOTSTRAP_SEED and int(w["reps"]) == BOOTSTRAP_REPS and
        np.array_equal(w["paper_ids"].astype(str), np.asarray(papers)))
    add("bootstrap_all_groups_valid_1000", all(int(x.auroc_valid_replicates) == 1000 for _, x in summ.iterrows()))

    # Independent recomputation of the primary M4 AUROC CI using the saved weight matrix.
    rec = []
    for i in range(10):
        for b in range(BOOTSTRAP_REPS):
            rec.append(roc_auc_score(y, scores["M4"][i], sample_weight=w["weights"][b].astype(np.float64)))
    rec = np.asarray(rec).reshape(10, BOOTSTRAP_REPS).mean(axis=0)
    target = bvals["M4_10seed_auroc"].mean(axis=0)
    add("primary_bootstrap_recomputed", bool(np.allclose(rec, target, atol=1e-12, rtol=0)),
        max_abs_diff=float(np.max(np.abs(rec - target))))

    ge2 = pd.read_csv(r / "E7_sensitivity_ge2_summary.csv")
    add("ge2_counts", bool((ge2.positives == 173).all() and (ge2.negatives == 207).all() and len(ge2) == 4))
    ge2_ps = pd.read_csv(r / "E7_sensitivity_ge2_per_seed.csv")
    yge = (manifest.n_no_segments.to_numpy() >= 2).astype(np.int64)
    dif = 0.0
    for _, row in ge2_ps.iterrows():
        m = recompute_metrics(yge, scores[row.model_key][int(row.seed)])
        dif = max(dif, abs(float(row.auroc) - m["auroc"]), abs(float(row.accuracy) - m["accuracy"]))
    add("ge2_per_seed_recomputed", len(ge2_ps) == 20 and dif <= 1e-12, max_abs_diff=dif)

    bsum = pd.read_csv(r / "E7_robustness_defect_burden_summary.csv")
    bps = pd.read_csv(r / "E7_robustness_defect_burden_per_seed.csv")
    bdiff = 0.0
    for _, row in bsum.iterrows():
        sub = bps[bps.model_group == row.model_group].spearman_rho.astype(float)
        bdiff = max(bdiff, abs(float(row.spearman_per_seed_mean) - sub.mean()),
                    abs(float(row.spearman_per_seed_sd) - sub.std(ddof=1)))
    add("burden_summary_matches_per_seed", bdiff <= 1e-12 and len(bsum) == 4 and len(bps) == 25,
        max_abs_diff=bdiff)

    wps = pd.read_csv(r / "E7_robustness_within_paper_summary.csv")
    byp = manifest.groupby("paper_uid").indices
    mixed = sorted(p for p, ix in byp.items() if len(np.unique(y[ix])) == 2)
    wdiff = 0.0
    for _, row in wps.iterrows():
        sc = scores[row.model_key][:int(row.n_seeds)]
        ds = []
        for i in range(sc.shape[0]):
            ds.append(np.mean([sc[i, byp[p][y[byp[p]] == 1]].mean() - sc[i, byp[p][y[byp[p]] == 0]].mean() for p in mixed]))
        wdiff = max(wdiff, abs(float(row.mean_difference_over_seeds) - np.mean(ds)))
    add("within_paper_summary_recomputed", len(mixed) == 60 and len(wps) == 4 and wdiff <= 1e-12 and
        all(int(x.valid_bootstrap_replicates) == 1000 for _, x in wps.iterrows()), max_abs_diff=wdiff)

    strata = pd.read_csv(r / "E7_robustness_strata.csv")
    add("strata_rows_and_balance", len(strata) == 24 and
        set(strata.stratifier) == {"word_count", "n_segments", "char_count"})
    pairs = strata.groupby(["stratifier", "stratum"]).first()
    add("strata_partition_all_reviews", all(int(pairs.loc[(s, "low_leq_median"), "n_total"] +
        pairs.loc[(s, "high_gt_median"), "n_total"]) == 380 for s in ["word_count", "n_segments", "char_count"]))
    sdiff = 0.0
    texts = {}
    for line in Path(args.texts).read_text(encoding="utf-8").splitlines():
        if line.strip():
            j = json.loads(line)
            texts[j["review_uid"]] = j["review_text"]
    wc = np.asarray([len(texts[x].split()) for x in manifest.review_uid], dtype=np.int64)
    cc = manifest.review_char_count.to_numpy(np.int64)
    sn = manifest.n_segments.to_numpy(np.int64)
    masks = {"word_count": (wc, float(np.median(wc))), "n_segments": (sn, float(np.median(sn))),
             "char_count": (cc, float(np.median(cc)))}
    nseeds_by_group = {"M4_10seed": 10, "M4_seed0_4": 5,
                      "E1_DeBERTa_v3_large_5seed": 5, "E1_RoBERTa_large_5seed": 5}
    for _, row in strata.iterrows():
        vals, cut = masks[row.stratifier]
        mask = vals <= cut if row.stratum == "low_leq_median" else vals > cut
        mk = row.model_key
        pts = [roc_auc_score(y[mask], scores[mk][i][mask]) for i in range(nseeds_by_group[row.model_group])]
        sdiff = max(sdiff, abs(float(row.auroc_mean) - np.mean(pts)), abs(float(row.n_total) - int(mask.sum())),
                    abs(float(row.median_cut) - cut))
    add("strata_points_and_cuts_recomputed", sdiff <= 1e-12, max_abs_diff=sdiff)

    comp = pd.read_csv(r / "E7_robustness_label_composition.csv")
    add("label_composition_counts", comp.n.sum() == 380 and int(comp.accepted.sum()) == 195 and int(comp.rejected.sum()) == 185)
    dc = pd.read_csv(r / "E7_decision_composition.csv")
    add("decision_composition_counts", dc.n.sum() == 380 and int(dc.loc[dc.decision == "accepted", "n"].sum()) == 195)
    add("trivial_baselines_valid", abs(json.loads((r / "E7_trivial_baselines.json").read_text())["prevalence"] - 272 / 380) < 1e-15)
    analysis = json.loads((r / "E7_analysis.json").read_text(encoding="utf-8"))
    add("analysis_json_sections", all(k in analysis for k in ["groups", "bootstrap", "defect_burden", "ge2_sensitivity",
        "within_paper", "strata", "composition"]) and analysis["bootstrap"]["seed"] == BOOTSTRAP_SEED)

    passed = sum(1 for x in checks if x["passed"])
    payload = {"created_at": datetime.now(TZ).isoformat(timespec="seconds"), "all_passed": passed == len(checks),
               "n_checks": len(checks), "n_passed": passed, "checks": checks,
               "metadata": {"source_sha256": snapshot["source_sha256"], "n_reviews": 380, "n_papers": 100,
                            "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_reps": BOOTSTRAP_REPS}}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E7_VERIFY_RESULT", json.dumps({"all_passed": payload["all_passed"], "n_checks": len(checks),
          "n_passed": passed}, ensure_ascii=False), flush=True)
    if not payload["all_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
