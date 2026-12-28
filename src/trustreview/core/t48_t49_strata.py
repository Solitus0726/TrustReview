# T4.8 + T4.9: stratified / within-paper AUROC / coverage, and minimum detectable effect (MDE).
# Both are zero-retrain, all recomputed from archived predictions and val probability caches (T4.8/T4.9 in plan §5).
# T4.8: venue×year stratified scores, within-paper AUROC, and one validation-set threshold shared across venues and years (threshold drift diagnostic),
# The share of "papers with only 1 review" and the performance of those rows.
# Protocol requirement: threshold drift is diagnostic only and must not enter the main table; if the difference is clear, report "needs recalibration by venue".
# T4.9: MDE for the typed subset from the interval width of a paper-clustered bootstrap: MDE = (z_{0.975}+z_{0.84}) × SE ≈ 2.8 × SE,
# SE is derived from interval half-width / 1.96. A conclusion whose interval crosses 0 must not be written as "better".
# Usage (server, working dir ~/trustreview/proj):
#   python t48_t49_strata.py --dataset all_2type_paper --out ~/trustreview/results/t48_t49.json

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score

COLS_M4 = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"
Z = (1.959964 + 0.8416212)          # Two-sided α=0.05, power=0.8
# Must check all 7 knobs: checking only lr/hidden would treat the 48 hyperparameter-grid runs as the baseline setting
# (each deviates in only one knob; this pitfall was hit once in the T3.6 redraw material)
BASE_KNOBS = {"lr": 0.005, "hidden_dim": 64, "n_layers": 2, "dropout": 0.5,
              "weight_decay": 0.001, "batch_size": 128, "max_mp_length": 4}


def m4_dirs(save_root, dataset):
    out = []
    for d in sorted(glob.glob(os.path.join(save_root, dataset, "*"))):
        ra, rt = os.path.join(d, "run_args.json"), os.path.join(d, "result.txt")
        if not (os.path.exists(ra) and os.path.exists(rt)):
            continue
        a = json.load(open(ra, encoding="utf-8"))
        if os.path.basename(str(a.get("edge_feature") or "")) != "feat_all.npz":
            continue
        if (a.get("edge_feature_cols") or "") != COLS_M4:
            continue
        if int(a.get("patience", 50)) != 50:
            continue
        off = False
        for k, v in BASE_KNOBS.items():
            try:
                if abs(float(a.get(k)) - float(v)) > 1e-9:
                    off = True
                    break
            except (TypeError, ValueError):
                off = True
                break
        if off:
            continue
        out.append((int(a.get("seed", -1)), d))
    # Deduplicate by seed: the main-table M4 for the same seed may have multiple copies (one in the P2 main table and one in T1.3),
    # Without deduplication, seeds 0/1/2 are counted twice (in the 13 measured runs there are 0,0,1,1,2,2). Keep the copy with the smallest directory number.
    # Note: directory names must be compared as integers; sorting by path string puts "137" before "15" and selects the wrong batch.
    seen, dedup = set(), []
    for seed, d in sorted(out, key=lambda x: (x[0], int(os.path.basename(x[1])))):
        if seed in seen:
            continue
        seen.add(seed)
        dedup.append((seed, d))
    return dedup


def boot_ci(y, p, groups, n_boot=1000, seed=0):
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    v = np.array(vals)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi), float(np.mean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--save_root", default="saves/MECCH")
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--val_probs", default=os.path.expanduser("~/trustreview/results/p2_probs"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    paper_of_row = {i: p for i, p in enumerate(df["Paper_id"].tolist())}
    src_of_row = {i: s for i, s in enumerate(df["source"].astype(str).tolist())}
    lab_of_row = {i: int(v) for i, v in enumerate(df["label"].tolist())}
    venue_of_paper = {p: p.split("_")[0] for p in df.Paper_id.unique()}
    year_of_paper = {p: p.split("_")[0][-4:] for p in df.Paper_id.unique()}

    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    row_of_node = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    # p2_probs stores prob by node index (no row_id saved), so here we must confirm the node index matches the CSV row number
    assert np.array_equal(row_of_node, np.arange(len(row_of_node))), \
        "The main figure's review node indices do not match the CSV row numbers; taking venue by row number will be misaligned"

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "note": 'T4.8/T4.9; zero retraining, all back-computed from archived predictions and val probabilities'}
    runs = m4_dirs(args.save_root, args.dataset)
    print('M4 baseline run: %d (seeds %s)' % (len(runs), [s for s, _ in runs]))

    # --- T4.8 ---
    t48 = {"per_seed": [], "venue_year": {}, "within_paper": {}, "coverage": {}}
    venue_acc = defaultdict(list)
    within_auc_all = []
    one_review_rows, one_review_hit = 0, []
    thr_list = []
    op = defaultdict(list)
    for seed, d in runs:
        z = np.load(os.path.join(d, "test_predictions.npz"), allow_pickle=False)
        nid, prob, label = z["node_id"].astype(np.int64), z["prob"][:, 1].astype(np.float64), z["label"].ravel().astype(np.int64)
        rows = row_of_node[nid]
        papers = np.array([paper_of_row[int(r)] for r in rows])
        venues = np.array([venue_of_paper[p] for p in papers])
        years = np.array([year_of_paper[p] for p in papers])
        # Validation-set threshold (if this seed's val probabilities are present)
        vp = os.path.join(args.val_probs, "M4_s%d.npz" % seed)
        thr = None
        if os.path.exists(vp):
            vz = np.load(vp, allow_pickle=False)
            vprob = vz["prob"][:, 1].astype(np.float64) if vz["prob"].ndim == 2 else vz["prob"].astype(np.float64)
            vlab = vz["label"].ravel().astype(np.int64)
            cand = np.linspace(0.05, 0.95, 91)
            accs = [accuracy_score(vlab, (vprob >= t).astype(int)) for t in cand]
            thr = float(cand[int(np.argmax(accs))])
            thr_list.append(thr)
        rec = {"seed": seed, "dir": d, "acc": round(float(accuracy_score(label, (prob >= 0.5).astype(int))), 6),
               "auroc": round(float(roc_auc_score(label, prob)), 6), "val_thr": thr}
        if thr is not None:
            rec["acc_at_val_thr"] = round(float(accuracy_score(label, (prob >= thr).astype(int))), 6)
        t48["per_seed"].append(rec)
        # input for the §5.6 PPV discussion: TPR/FPR at the validation-set threshold operating point (overall and for the two source subsets; subset definition matches the T4.9 split pairs)
        if thr is not None:
            pred = (prob >= thr).astype(int)
            srcs = np.array([src_of_row[int(r)] for r in rows])

            def op_of(m):
                if int(m.sum()) == 0 or len(np.unique(label[m])) < 2:
                    return None
                return {"n": int(m.sum()),
                        "tpr": round(float((pred[m][label[m] == 1] == 1).mean()), 6),
                        "fpr": round(float((pred[m][label[m] == 0] == 1).mean()), 6)}

            op["all"].append(op_of(np.ones(len(label), bool)))
            op["orig_vs_concat"].append(op_of((srcs == "original_review") | (srcs == "concatenate")))
            op["llm"].append(op_of(srcs == "LLM"))
        for v in np.unique(venues):
            m = venues == v
            if len(np.unique(label[m])) < 2:
                continue
            venue_acc[("%s|%s" % (v, years[m][0]))].append(roc_auc_score(label[m], prob[m]))
        # Within-paper AUROC: papers whose test side has both classes
        for p in np.unique(papers):
            m = papers == p
            if len(np.unique(label[m])) == 2:
                within_auc_all.append(float(roc_auc_score(label[m], prob[m])))
            if m.sum() == 1:
                one_review_rows += 1
                one_review_hit.append(int((prob[m] >= 0.5).astype(int)[0] == label[m][0]))
    for k, v in sorted(venue_acc.items()):
        t48["venue_year"][k] = {"n_seed": len(v), "auroc_mean": round(float(np.mean(v)), 6),
                                "auroc_sd": round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else None}
    t48["within_paper"] = {"n_paper_seed_obs": len(within_auc_all),
                           "auroc_mean": round(float(np.mean(within_auc_all)), 6),
                           "auroc_sd": round(float(np.std(within_auc_all, ddof=1)), 6)}
    t48["coverage"] = {"n_papers": int(df.Paper_id.nunique()),
                       "n_papers_one_review": int((df.groupby("Paper_id").size() == 1).sum()),
                       "one_review_rows_over_all_runs": int(one_review_rows),
                       "one_review_acc": round(float(np.mean(one_review_hit)), 6) if one_review_hit else None,
                       "val_thr_mean": round(float(np.mean(thr_list)), 6) if thr_list else None,
                       "val_thr_sd": round(float(np.std(thr_list, ddof=1)), 6) if len(thr_list) > 1 else None}

    # --- T4.8 addendum: threshold drift diagnostic (required by plan §5 T4.8; diagnostic only, not part of the main table definition) ---
    # Approach: within each venue×year bucket, select the threshold using that bucket's validation rows, and compare with the global validation-set threshold;
    # Then check how the test accuracy of that bin changes when the global threshold is replaced by a within-bin threshold. If the difference is clear, report "needs recalibration by venue".
    MIN_VAL_ROWS = 100
    cand = np.linspace(0.05, 0.95, 91)
    drift_val = defaultdict(list)
    impact = []
    for seed, d in runs:
        vp = os.path.join(args.val_probs, "M4_s%d.npz" % seed)
        if not os.path.exists(vp):
            continue
        vz = np.load(vp, allow_pickle=False)
        vprob = vz["prob"][:, 1].astype(np.float64) if vz["prob"].ndim == 2 else vz["prob"].astype(np.float64)
        vlab = vz["label"].ravel().astype(np.int64)
        vmask = vz["mask_val"].astype(bool)
        gthr = next((r["val_thr"] for r in t48["per_seed"] if r["seed"] == seed), None)
        if gthr is None:
            continue
        vp_, vl_ = vprob[vmask], vlab[vmask]
        vk = np.array([("%s|%s" % (venue_of_paper[paper_of_row[int(r)]],
                                   year_of_paper[paper_of_row[int(r)]])) for r in row_of_node[vmask]])
        tz = t48["per_seed"][[r["seed"] for r in t48["per_seed"]].index(seed)]
        tacc_global = tz.get("acc_at_val_thr")
        for k in np.unique(vk):
            m = vk == k
            if int(m.sum()) < MIN_VAL_ROWS or len(np.unique(vl_[m])) < 2:
                continue
            accs = [accuracy_score(vl_[m], (vp_[m] >= t).astype(int)) for t in cand]
            sth = float(cand[int(np.argmax(accs))])
            drift_val[k].append(sth)
            if tacc_global is not None:
                z = np.load(os.path.join(d, "test_predictions.npz"), allow_pickle=False)
                nid = z["node_id"].astype(np.int64)
                prob = z["prob"][:, 1].astype(np.float64)
                label = z["label"].ravel().astype(np.int64)
                tk = np.array([("%s|%s" % (venue_of_paper[paper_of_row[int(r)]],
                                           year_of_paper[paper_of_row[int(r)]])) for r in row_of_node[nid]])
                tm = tk == k
                if tm.sum() >= 30 and len(np.unique(label[tm])) == 2:
                    impact.append({"venue_year": k, "n_test": int(tm.sum()),
                                   "acc_global_thr": float(accuracy_score(label[tm], (prob[tm] >= gthr).astype(int))),
                                   "acc_stratum_thr": float(accuracy_score(label[tm], (prob[tm] >= sth).astype(int)))})
    if drift_val:
        per = {k: {"n_seed": len(v), "thr_mean": round(float(np.mean(v)), 6),
                   "thr_sd": round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else None,
                   "thr_min": round(float(np.min(v)), 6), "thr_max": round(float(np.max(v)), 6)}
               for k, v in sorted(drift_val.items())}
        allth = [x for v in drift_val.values() for x in v]
        byv = defaultdict(list)
        for x in impact:
            byv[x["venue_year"]].append(x)
        t48["threshold_drift"] = {
            "per_venue_year": per,
            "global_val_thr_mean": t48["coverage"]["val_thr_mean"],
            "range_across_strata": [round(float(np.min(allth)), 6), round(float(np.max(allth)), 6)],
            "spread_across_strata": round(float(np.max(allth) - np.min(allth)), 6),
            "impact_of_using_stratum_thr": {k: {
                "n_test": v[0]["n_test"],
                "acc_global_thr_mean": round(float(np.mean([x["acc_global_thr"] for x in v])), 6),
                "acc_stratum_thr_mean": round(float(np.mean([x["acc_stratum_thr"] for x in v])), 6),
                "delta_acc_mean": round(float(np.mean([x["acc_stratum_thr"] - x["acc_global_thr"] for x in v])), 6)}
                for k, v in sorted(byv.items())},
            "min_val_rows_per_stratum": MIN_VAL_ROWS,
            "note": 'Diagnostic only: how much the within-bin threshold differs from the global threshold, and how much the test accuracy changes when switching to the within-bin threshold;'
                    '**Must not enter the main-table basis** (the main table uniformly uses the global validation-set threshold)'}
    out["T4_8"] = t48

    # --- T4.8 addendum: operating points and priors for the §5.6 PPV discussion (the PPV curve itself belongs to §5.6/P5) ---
    n_lab1 = int((df["label"].astype(int) == 1).sum())
    ppv = {"operating_point_at_val_thr": {}, "corpus_prior": {
        "n_rows": int(len(df)), "n_fake": n_lab1, "prevalence": round(n_lab1 / len(df), 6),
        "note": 'Corpus-wide prior; priors differ across test-side subsets, so PPV curves must be given per subset'},
        "coverage_input": {"n_papers": int(df.Paper_id.nunique()),
                           "papers_with_single_review": int((df.groupby("Paper_id").size() == 1).sum()),
                           "note": 'A submission with only 1 review invalidates all within-paper consistency cues (z recorded as 0); deployment must first determine whether it can be handled'}}
    for k, v in op.items():
        v = [x for x in v if x]
        if not v:
            continue
        ppv["operating_point_at_val_thr"][k] = {
            "n": v[0]["n"], "n_seed": len(v),
            "tpr_mean": round(float(np.mean([x["tpr"] for x in v])), 6),
            "fpr_mean": round(float(np.mean([x["fpr"] for x in v])), 6),
            "tpr_sd": round(float(np.std([x["tpr"] for x in v], ddof=1)), 6) if len(v) > 1 else None,
            "fpr_sd": round(float(np.std([x["fpr"] for x in v], ddof=1)), 6) if len(v) > 1 else None}
    ppv["note"] = ('working point = the threshold each seed selects itself on the validation set; TPR/FPR are computed on the test side.'
                   'The subset criteria are consistent with the T4.9 typing pairs (orig_vs_concat = original true + cross-paper concatenation, llm = LLM true + LLM false).'
                   '**The PPV curve itself is a deliverable of §5.6/P5**; here we only prepare the inputs.')
    t48["ppv_inputs"] = ppv
    for k, v in ppv["operating_point_at_val_thr"].items():
        print('  [PPV input] %-14s n=%-5d TPR %.4f  FPR %.4f' % (k, v["n"], v["tpr_mean"], v["fpr_mean"]))
    print('  venue×year %d bins; within-paper AUROC %.4f (n=%d); papers with 1 review %d; 1-review rows recorded with run %d, hit rate %s'
          % (len(t48["venue_year"]), t48["within_paper"]["auroc_mean"], t48["within_paper"]["n_paper_seed_obs"],
             t48["coverage"]["n_papers_one_review"], one_review_rows, t48["coverage"]["one_review_acc"]))

    # --- T4.9: MDE for type pairs ---
    # Protocol matches p2_stats.py: within each replicate, recompute AUROC per seed and then average,
    # Otherwise the interval would contain only one variance source (paper resampling) and not seed variance, making the MDE too small.
    preds = []
    for seed, d in runs:
        z = np.load(os.path.join(d, "test_predictions.npz"), allow_pickle=False)
        preds.append((z["node_id"].astype(np.int64), z["prob"][:, 1].astype(np.float64),
                      z["label"].ravel().astype(np.int64)))
    nid0, _, lab0 = preds[0]
    for nid_k, _, lab_k in preds[1:]:
        if not (np.array_equal(nid0, nid_k) and np.array_equal(lab0, lab_k)):
            raise SystemExit('Test set nodes/labels differ across seeds, cannot average across seeds')
    rows0 = row_of_node[nid0]
    src0 = np.array([src_of_row[int(r)] for r in rows0])
    grp0 = np.array([paper_of_row[int(r)] for r in rows0])

    orig = src0 == "original_review"
    conc = src0 == "concatenate"
    llmf = (src0 == "LLM") & (lab0 == 1)
    llmr = (src0 == "LLM") & (lab0 == 0)
    pair_specs = [
        ("ORIG vs CONCAT", orig | conc, conc, 'CONCAT (concatenation false)'),
        ("ORIG vs LLM-F", orig | llmf, llmf, 'LLM-F (LLM fabrication)'),
        ("LLM-R vs LLM-F", llmr | llmf, llmf, 'LLM-F (LLM fabrication)'),
        ("CONCAT vs LLM-F", conc | llmf, llmf, 'LLM-F (LLM fabrication)'),
    ]
    t49 = {}
    for name, m, pos_m, pos_name in pair_specs:
        if m.sum() < 30:
            t49[name] = {"n": int(m.sum()), "status": 'Insufficient samples'}
            continue
        y = pos_m[m].astype(np.int64)
        g = grp0[m]
        if len(np.unique(y)) < 2:
            t49[name] = {"n": int(m.sum()), "status": 'Only one side of this pair'}
            continue
        full = [roc_auc_score(y, p[m]) for _, p, _ in preds]
        uniq = np.unique(g)
        idx_by = {gg: np.where(g == gg)[0] for gg in uniq}
        rng = np.random.RandomState(0)
        reps = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[gg] for gg in pick])
            if len(np.unique(y[idx])) < 2:
                continue
            reps.append(float(np.mean([roc_auc_score(y[idx], p[m][idx]) for _, p, _ in preds])))
        reps = np.array(reps)
        lo, hi = (float(x) for x in np.percentile(reps, [2.5, 97.5]))
        se = (hi - lo) / (2 * 1.959964)
        t49[name] = {"n": int(m.sum()), "n_paper_clusters": int(len(uniq)), "n_seed": len(preds),
                     "positive_class": pos_name,
                     "auroc_mean_over_seeds": round(float(np.mean(full)), 6),
                     "ci95": [round(lo, 6), round(hi, 6)],
                     "se": round(se, 6), "mde_80pct": round(Z * se, 6),
                     "note": 'MDE = (1.96+0.84)×SE; intervals obtained from 1,000 cluster bootstraps per paper,'
                             'Within each replicate, recompute per seed and then average (including seed variance);'
                             'differences smaller than the MDE cannot be distinguished from noise and must not be written as "better"'}
        print('  [MDE] %-18s n=%-5d positive class=%-18s AUROC %.4f [%.4f, %.4f] SE %.4f MDE %.4f'
              % (name, m.sum(), pos_name, t49[name]["auroc_mean_over_seeds"], lo, hi, se, t49[name]["mde_80pct"]))
    out["T4_9"] = {"pairs": t49, "alpha": 0.05, "power": 0.8, "n_boot": args.n_boot,
                   "note": 'MDE for subtype pairs; positive class explicitly hardcoded by source; intervals include seed variance; conclusions crossing 0 must not be written as better'}

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
