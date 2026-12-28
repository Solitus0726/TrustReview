#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


E7_ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP_SEED = 20261216
BOOTSTRAP_REPS = 1000
THRESHOLD = 0.5
METRICS = ["auroc", "accuracy", "macro_f1", "precision", "recall", "fpr", "balanced_accuracy"]


def binary_metrics(y, score):
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    pred = (score >= THRESHOLD).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    f1_pos = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    f1_neg = 2 * tn / (2 * tn + fn + fp) if 2 * tn + fn + fp else 0.0
    return {
        "n": int(len(y)), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
        "predicted_positive": int(pred.sum()), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "auroc": float(roc_auc_score(y, score)),
        "accuracy": float((tp + tn) / len(y)), "macro_f1": float((f1_pos + f1_neg) / 2.0),
        "precision": float(precision), "recall": float(recall), "fpr": float(fpr),
        "balanced_accuracy": float(0.5 * (recall + tnr)),
    }


def make_main_weights(manifest, papers):
    pindex = {p: i for i, p in enumerate(papers)}
    rowpaper = np.asarray([pindex[p] for p in manifest["paper_uid"].astype(str)], dtype=np.int64)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    draws = rng.randint(0, len(papers), size=(BOOTSTRAP_REPS, len(papers)))
    mult = np.zeros((BOOTSTRAP_REPS, len(papers)), dtype=np.uint16)
    for b in range(BOOTSTRAP_REPS):
        np.add.at(mult[b], draws[b], 1)
    weights = mult[:, rowpaper].astype(np.int32)
    return weights, rowpaper, draws


def bootstrap_auroc_matrix(scores, y, weights):
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    out = np.full((scores.shape[0], weights.shape[0]), np.nan, dtype=np.float64)
    for i in range(scores.shape[0]):
        for b in range(weights.shape[0]):
            w = weights[b]
            if np.sum((y == 1) & (w > 0)) == 0 or np.sum((y == 0) & (w > 0)) == 0:
                continue
            out[i, b] = roc_auc_score(y, scores[i], sample_weight=w)
    return out


def summarize_group(scores, y, weights, group_id):
    per_metric = {}
    rows = []
    for i in range(scores.shape[0]):
        m = binary_metrics(y, scores[i])
        rows.append(dict(model_group=group_id, seed_index=i, **m))
    for metric in METRICS:
        vals = np.asarray([r[metric] for r in rows], dtype=np.float64)
        per_metric[metric] = {"mean": float(vals.mean()), "sd_sample": float(vals.std(ddof=1))}
    boot = bootstrap_auroc_matrix(scores, y, weights)
    valid = np.all(np.isfinite(boot), axis=0)
    avg = boot[:, valid].mean(axis=0)
    ci = np.quantile(avg, [0.025, 0.975]) if len(avg) else [float("nan"), float("nan")]
    per_metric["auroc"]["ci_low"] = float(ci[0])
    per_metric["auroc"]["ci_high"] = float(ci[1])
    per_metric["auroc"]["valid_replicates"] = int(valid.sum())
    return per_metric, rows, boot, valid, avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(E7_ROOT / "results"))
    ap.add_argument("--texts", default=str(E7_ROOT / "work" / "E7_external_texts.jsonl"))
    args = ap.parse_args()
    r = Path(args.results)
    manifest = pd.read_csv(r / "E7_external_manifest.csv")
    if len(manifest) != 380 or int(manifest.expert_label.sum()) != 272 or int((manifest.expert_label == 0).sum()) != 108:
        raise ValueError("unexpected external manifest counts")
    y = manifest.expert_label.to_numpy(dtype=np.int64)
    m4z = np.load(r / "E7_external_m4_predictions.npz", allow_pickle=False)
    e1z = np.load(r / "E7_external_e1_predictions.npz", allow_pickle=False)
    if not np.array_equal(m4z["labels"], y) or not np.array_equal(e1z["labels"], y):
        raise ValueError("prediction labels differ from manifest")
    if not np.array_equal(m4z["node_id"], np.arange(380)):
        raise ValueError("M4 node order is not manifest order")
    if not (m4z["prob"][:, :, 1].shape == (10, 380) and m4z["logits"].shape == (10, 380, 2)):
        raise ValueError("unexpected M4 prediction shape")
    if e1z["deberta_v3_large_prob"].shape != (5, 380) or e1z["roberta_large_prob"].shape != (5, 380):
        raise ValueError("unexpected E1 probability shape")
    if not np.isfinite(m4z["prob"]).all():
        raise ValueError("non-finite M4 probabilities")
    if not np.isfinite(e1z["deberta_v3_large_logits"]).all() or not np.isfinite(e1z["roberta_large_logits"]).all():
        raise ValueError("non-finite E1 logits")

    texts = {}
    for line in Path(args.texts).read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            texts[t["review_uid"]] = t["review_text"]
    wc = np.asarray([len(texts[x].split()) for x in manifest.review_uid.astype(str)], dtype=np.int64)
    char_count = manifest.review_char_count.to_numpy(dtype=np.int64)
    seg_count = manifest.n_segments.to_numpy(dtype=np.int64)

    score_sets = {
        "M4": m4z["prob"][:, :, 1].astype(np.float64),
        "E1_DeBERTa_v3_large": e1z["deberta_v3_large_prob"].astype(np.float64),
        "E1_RoBERTa_large": e1z["roberta_large_prob"].astype(np.float64),
    }
    groups = [
        ("M4_10seed", "M4", np.arange(10), "primary"),
        ("M4_seed0_4", "M4", np.arange(5), "secondary_descriptive"),
        ("E1_DeBERTa_v3_large_5seed", "E1_DeBERTa_v3_large", np.arange(5), "secondary_descriptive"),
        ("E1_RoBERTa_large_5seed", "E1_RoBERTa_large", np.arange(5), "secondary_descriptive"),
    ]
    papers = sorted(manifest["paper_uid"].astype(str).unique().tolist())
    weights, rowpaper, draws = make_main_weights(manifest, papers)
    np.savez_compressed(str(r / "E7_bootstrap_weights.npz"), weights=weights, row_id=np.arange(380, dtype=np.int64),
                        paper_ids=np.asarray(papers, dtype="U"), paper_index=rowpaper.astype(np.int16),
                        seed=np.int64(BOOTSTRAP_SEED), reps=np.int64(BOOTSTRAP_REPS))

    all_per_seed = []
    summary_rows = []
    group_details = {}
    boot_store = {}
    for gid, mk, idx, role in groups:
        scores = score_sets[mk][idx]
        summary, rows, boot, valid, avg = summarize_group(scores, y, weights, gid)
        for i, row in enumerate(rows):
            row["model_key"] = mk
            row["seed"] = int(idx[i])
            row["model_group"] = gid
            row["role"] = role
            if gid != "M4_seed0_4":
                all_per_seed.append(row)
        row = {"model_group": gid, "model_key": mk, "role": role, "n_seeds": int(len(idx)),
               "seed_indices": ",".join(str(int(x)) for x in idx), "threshold": THRESHOLD}
        for metric in METRICS:
            row[metric + "_mean"] = summary[metric]["mean"]
            row[metric + "_sd"] = summary[metric]["sd_sample"]
            if metric == "auroc":
                row["auroc_ci_low"] = summary[metric]["ci_low"]
                row["auroc_ci_high"] = summary[metric]["ci_high"]
                row["auroc_valid_replicates"] = summary[metric]["valid_replicates"]
        summary_rows.append(row)
        group_details[gid] = summary
        boot_store[gid + "_auroc"] = boot
        print("GROUP_SUMMARY", gid, json.dumps(row), flush=True)

    per_seed_df = pd.DataFrame(all_per_seed)
    cols = ["model_group", "model_key", "seed", "role", "n", "positives", "negatives", "threshold",
            "predicted_positive", "tp", "fn", "fp", "tn"] + METRICS
    per_seed_df["threshold"] = THRESHOLD
    per_seed_df[cols].to_csv(r / "E7_external_per_seed.csv", index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(r / "E7_external_summary.csv", index=False)
    np.savez_compressed(str(r / "E7_bootstrap_values.npz"), **boot_store)

    prevalence = float(y.mean())
    trivial = {
        "prevalence": prevalence,
        "all_positive": binary_metrics(y, np.ones(380, dtype=np.float64)),
        "all_negative": binary_metrics(y, np.zeros(380, dtype=np.float64)),
        "note": "majority is all-positive at prevalence 272/380. AUROC is not a meaningful ranking metric for constant predictions.",
    }
    (r / "E7_trivial_baselines.json").write_text(json.dumps(trivial, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Robustness 1: burden gradient and the >=2 No sensitivity endpoint.
    n_no = manifest.n_no_segments.to_numpy(dtype=np.int64)
    burden_per_seed = []
    burden_summary = []
    burden_dist = []
    w2 = weights
    for gid, mk, idx, role in groups:
        scores = score_sets[mk][idx]
        rhos = []
        for i, sidx in enumerate(idx):
            rho = float(spearmanr(n_no, scores[i]).statistic)
            rhos.append(rho)
            burden_per_seed.append({"model_group": gid, "model_key": mk, "seed": int(sidx), "spearman_rho": rho})
        mean_score = scores.mean(axis=0)
        rho_avg = float(spearmanr(n_no, mean_score).statistic)
        # Paper-cluster bootstrap of the seed-averaged Spearman correlation.
        boots = []
        for b in range(BOOTSTRAP_REPS):
            keep = np.repeat(np.arange(380), w2[b])
            if len(keep) and len(np.unique(n_no[keep])) > 1 and len(np.unique(mean_score[keep])) > 1:
                boots.append(float(spearmanr(n_no[keep], mean_score[keep]).statistic))
        boots = np.asarray([x for x in boots if np.isfinite(x)])
        lo, hi = np.quantile(boots, [0.025, 0.975])
        burden_summary.append({"model_group": gid, "model_key": mk, "role": role,
                               "n_reviews": 380, "n_seeds": len(idx),
                               "spearman_per_seed_mean": float(np.mean(rhos)),
                               "spearman_per_seed_sd": float(np.std(rhos, ddof=1)),
                               "spearman_per_seed_min": float(np.min(rhos)), "spearman_per_seed_max": float(np.max(rhos)),
                               "spearman_seed_averaged_score": rho_avg,
                               "spearman_seed_averaged_ci_low": float(lo),
                               "spearman_seed_averaged_ci_high": float(hi),
                               "valid_bootstrap_replicates": int(len(boots))})
        for bin_name, mask in [("0", n_no == 0), ("1", n_no == 1), ("2", n_no == 2), (">=3", n_no >= 3)]:
            q = mean_score[mask]
            fixed_pred_rate = float(np.mean((scores[:, mask] >= THRESHOLD).mean(axis=0)))
            burden_dist.append({"model_group": gid, "n_no_bin": bin_name, "n_reviews": int(mask.sum()),
                                "expert_deficient_share": float(y[mask].mean()),
                                "mean_fake_score_seed_averaged": float(q.mean()),
                                "sd_fake_score_seed_averaged": float(q.std(ddof=1)),
                                "median_fake_score_seed_averaged": float(np.median(q)),
                                "q1_fake_score_seed_averaged": float(np.quantile(q, 0.25)),
                                "q3_fake_score_seed_averaged": float(np.quantile(q, 0.75)),
                                "mean_predicted_positive_rate_at_0.5": fixed_pred_rate})
    pd.DataFrame(burden_per_seed).to_csv(r / "E7_robustness_defect_burden_per_seed.csv", index=False)
    pd.DataFrame(burden_summary).to_csv(r / "E7_robustness_defect_burden_summary.csv", index=False)
    pd.DataFrame(burden_dist).to_csv(r / "E7_robustness_burden_distribution.csv", index=False)

    y_ge2 = (n_no >= 2).astype(np.int64)
    ge2_rows, ge2_summary = [], []
    for gid, mk, idx, role in groups:
        scores = score_sets[mk][idx]
        summ, rows, boot, valid, avg = summarize_group(scores, y_ge2, weights, gid)
        for i, row in enumerate(rows):
            row.update({"model_key": mk, "seed": int(idx[i]), "model_group": gid, "role": role,
                        "threshold": THRESHOLD})
            if gid != "M4_seed0_4":
                ge2_rows.append(row)
        out = {"model_group": gid, "model_key": mk, "role": role, "n_seeds": int(len(idx)),
               "positive_definition": "n_no_segments >= 2", "positives": int(y_ge2.sum()),
               "negatives": int((y_ge2 == 0).sum()), "threshold": THRESHOLD}
        for metric in METRICS:
            out[metric + "_mean"] = summ[metric]["mean"]
            out[metric + "_sd"] = summ[metric]["sd_sample"]
            if metric == "auroc":
                out["auroc_ci_low"] = summ[metric]["ci_low"]; out["auroc_ci_high"] = summ[metric]["ci_high"]
                out["auroc_valid_replicates"] = summ[metric]["valid_replicates"]
        ge2_summary.append(out)
        print("GE2_SUMMARY", gid, json.dumps(out), flush=True)
    ge2_seed_cols = ["model_group", "model_key", "seed", "role", "n", "positives", "negatives", "threshold",
                     "predicted_positive", "tp", "fn", "fp", "tn"] + METRICS
    pd.DataFrame(ge2_rows)[ge2_seed_cols].to_csv(r / "E7_sensitivity_ge2_per_seed.csv", index=False)
    pd.DataFrame(ge2_summary).to_csv(r / "E7_sensitivity_ge2_summary.csv", index=False)

    # Robustness 2: within-paper contrast on the 60 mixed papers.
    by_paper = {}
    for p, idxs in manifest.groupby("paper_uid").indices.items():
        by_paper[str(p)] = np.asarray(idxs, dtype=np.int64)
    mixed = sorted([p for p, idxs in by_paper.items() if len(np.unique(y[idxs])) == 2])
    if len(mixed) != 60:
        raise ValueError("expected 60 mixed papers, got {}".format(len(mixed)))
    rngm = np.random.RandomState(BOOTSTRAP_SEED)
    drawm = rngm.randint(0, len(mixed), size=(BOOTSTRAP_REPS, len(mixed)))
    within_rows, within_seed, within_store = [], [], {}
    for gid, mk, idx, role in groups:
        scores = score_sets[mk][idx]
        seed_diffs, seed_pos = [], []
        seed_boot = []
        for i in range(len(idx)):
            diffs = np.asarray([scores[i, by_paper[p][y[by_paper[p]] == 1]].mean() -
                                scores[i, by_paper[p][y[by_paper[p]] == 0]].mean() for p in mixed])
            seed_diffs.append(float(diffs.mean())); seed_pos.append(int((diffs > 0).sum()))
            seed_boot.append(diffs[drawm].mean(axis=1))
            within_seed.append({"model_group": gid, "model_key": mk, "seed": int(idx[i]),
                                "n_mixed_papers": 60, "mean_difference": float(diffs.mean()),
                                "positive_difference_papers": int((diffs > 0).sum())})
        seed_diffs = np.asarray(seed_diffs); seed_pos = np.asarray(seed_pos)
        sb = np.asarray(seed_boot)
        avg_boot = sb.mean(axis=0)
        ci = np.quantile(avg_boot, [0.025, 0.975])
        avg_scores = scores.mean(axis=0)
        avg_diffs = np.asarray([avg_scores[by_paper[p][y[by_paper[p]] == 1]].mean() -
                                avg_scores[by_paper[p][y[by_paper[p]] == 0]].mean() for p in mixed])
        row = {"model_group": gid, "model_key": mk, "role": role, "n_seeds": int(len(idx)),
               "n_mixed_papers": 60, "mean_difference_over_seeds": float(seed_diffs.mean()),
               "sd_difference_over_seeds": float(seed_diffs.std(ddof=1)),
               "positive_difference_papers_mean_over_seeds": float(seed_pos.mean()),
               "positive_difference_papers_min": int(seed_pos.min()),
               "positive_difference_papers_max": int(seed_pos.max()),
               "mean_difference_seed_averaged_scores": float(avg_diffs.mean()),
               "positive_difference_papers_seed_averaged_scores": int((avg_diffs > 0).sum()),
               "bootstrap_ci_low": float(ci[0]), "bootstrap_ci_high": float(ci[1]),
               "valid_bootstrap_replicates": int(np.isfinite(avg_boot).sum())}
        within_rows.append(row)
        within_store[gid + "_within_paper_boot"] = avg_boot
        print("WITHIN_PAPER_SUMMARY", gid, json.dumps(row), flush=True)
    pd.DataFrame(within_seed).to_csv(r / "E7_robustness_within_paper_per_seed.csv", index=False)
    pd.DataFrame(within_rows).to_csv(r / "E7_robustness_within_paper_summary.csv", index=False)
    np.savez_compressed(str(r / "E7_within_paper_bootstrap.npz"), **within_store,
                        mixed_paper_ids=np.asarray(mixed, dtype="U"), seed=np.int64(BOOTSTRAP_SEED))

    # Composition and median-split AUROC for word count, segment count, and character count.
    comp_rows = []
    for lab, name in [(0, "not_flagged"), (1, "expert_deficient")]:
        mask = y == lab
        sd = manifest.loc[mask, "decision"].value_counts().to_dict()
        comp_rows.append({"label": name, "n": int(mask.sum()), "word_count_mean": float(wc[mask].mean()),
                          "word_count_median": float(np.median(wc[mask])), "word_count_q1": float(np.quantile(wc[mask], .25)),
                          "word_count_q3": float(np.quantile(wc[mask], .75)), "char_count_mean": float(char_count[mask].mean()),
                          "char_count_median": float(np.median(char_count[mask])), "n_segments_mean": float(seg_count[mask].mean()),
                          "n_segments_median": float(np.median(seg_count[mask])), "accepted": int(sd.get("accepted", 0)),
                          "rejected": int(sd.get("rejected", 0))})
    pd.DataFrame(comp_rows).to_csv(r / "E7_robustness_label_composition.csv", index=False)
    dec_counts = []
    for d in ["accepted", "rejected"]:
        for lab, name in [(0, "not_flagged"), (1, "expert_deficient")]:
            mask = (manifest.decision.astype(str) == d) & (y == lab)
            dec_counts.append({"decision": d, "label": name, "n": int(mask.sum()),
                               "share_within_decision": float(mask.sum() / (manifest.decision.astype(str) == d).sum())})
    pd.DataFrame(dec_counts).to_csv(r / "E7_decision_composition.csv", index=False)

    rng = np.random.RandomState(BOOTSTRAP_SEED)
    strata_specs = [("word_count", wc, float(np.median(wc))), ("n_segments", seg_count, float(np.median(seg_count))),
                    ("char_count", char_count, float(np.median(char_count)))]
    strata_rows = []
    for metric_name, vals, cut in strata_specs:
        for side, mask in [("low_leq_median", vals <= cut), ("high_gt_median", vals > cut)]:
            if y[mask].min() == y[mask].max():
                continue
            for gid, mk, idx, role in groups:
                sb = bootstrap_auroc_matrix(score_sets[mk][idx][:, mask], y[mask], weights[:, mask])
                vv = np.all(np.isfinite(sb), axis=0)
                avg = sb[:, vv].mean(axis=0)
                lo, hi = np.quantile(avg, [0.025, 0.975]) if len(avg) else [float("nan"), float("nan")]
                pts = np.asarray([roc_auc_score(y[mask], score_sets[mk][i][mask]) for i in idx])
                strata_rows.append({"model_group": gid, "model_key": mk, "role": role, "stratifier": metric_name,
                                    "median_cut": cut, "stratum": side, "n_total": int(mask.sum()),
                                    "n_positive": int(y[mask].sum()), "n_negative": int((y[mask] == 0).sum()),
                                    "auroc_mean": float(pts.mean()), "auroc_sd_sample": float(pts.std(ddof=1)),
                                    "auroc_ci_low": float(lo), "auroc_ci_high": float(hi),
                                    "valid_replicates": int(vv.sum())})
    pd.DataFrame(strata_rows).to_csv(r / "E7_robustness_strata.csv", index=False)

    analysis = {
        "n_reviews": 380, "n_papers": 100, "positive_label": "E7_expert_deficient",
        "positive_rule": "at least one reliability=No segment", "positives": 272, "negatives": 108,
        "prevalence": prevalence, "threshold": THRESHOLD,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "reps": BOOTSTRAP_REPS, "unit": "paper",
                      "resample": "100 papers with replacement, preserve all reviews and multiplicity",
                      "valid_counts": {g[0]: group_details[g[0]]["auroc"]["valid_replicates"] for g in groups}},
        "groups": group_details, "per_seed_file": "E7_external_per_seed.csv",
        "summary_file": "E7_external_summary.csv", "trivial_baselines": trivial,
        "defect_burden": burden_summary, "burden_distribution": burden_dist,
        "ge2_sensitivity": ge2_summary, "within_paper": within_rows,
        "strata": strata_rows, "composition": comp_rows,
        "metric_definitions": {
            "auroc": "ranking AUROC for y=1 expert deficient using score=prob_fake",
            "fixed_threshold": "score >= 0.5, original argmax threshold, frozen before external evaluation",
            "precision_recall_fpr": "positive class is expert_deficient (1), negative class is no expert No-flagged segment (0)",
            "macro_f1": "unweighted mean of positive-class and negative-class F1",
            "within_paper_difference": "within each mixed paper, mean fake_score of expert-deficient reviews minus mean of not-flagged reviews",
            "word_count": "whitespace-delimited tokens of reconstructed review; median split <= vs >",
            "char_count": "characters in reconstructed review; supplemental median split",
        },
    }
    (r / "E7_analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E7_EVALUATION_DONE")


if __name__ == "__main__":
    main()
