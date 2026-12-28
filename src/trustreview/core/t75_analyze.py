# T7.5 analysis: after removing template words, how much does the detector retain on "fingerprint rows".
#
# Protocol (frozen, no retraining):
# * Threshold = the threshold each seed selected on the validation set back in T4.4 (val_thr_per_seed in t44_t45.json),
# Both arms share the same threshold; at deployment the threshold does not change with the corpus.
# * Fingerprint rows = test rows in the raw review text that contain 11 fingerprint words (determined by the same rule in t75_neutralize.py).
# * Per-node probabilities for the raw arm come directly from test_predictions.npz in the run directory; the neut arm uses the output of t44_score.py.
# * Intervals use a 1,000-iteration bootstrap clustered by paper; verdicts use the three-way scheme with a ±0.01 equivalence bound.
#
# Usage (server, working dir ~/trustreview/proj):
#   python t75_analyze.py --out ~/trustreview/out/t75_result.json

import argparse
import collections
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CSV = "data/rebu_reviews/dataset0416_rebuttal.csv"
SAVES = "saves/MECCH/all_2type_paper"
M4 = ["15", "16", "17", "18", "19", "20", "21", "22", "24", "27"]
M0 = ["2", "4", "6", "9", "8", "10", "11", "12", "13", "14"]
TOK = re.compile(r"\b[A-Z][A-Za-z]*[A-Z][A-Za-z]*\b")
BOUND = 0.01


def fp_tokens(df, min_df=30):
    is_fake = ((df["source"] == "LLM") & (df["label"] == 1)).values
    df_fake, df_other = collections.Counter(), collections.Counter()
    for i, t in enumerate(df["review"].fillna("").astype(str)):
        tgt = df_fake if is_fake[i] else df_other
        for tok in set(TOK.findall(t)):
            tgt[tok] += 1
    return sorted([t for t, c in df_fake.items() if c >= min_df and df_other[t] == 0],
                  key=lambda t: -df_fake[t])


def auroc(y, s):
    y = np.asarray(y)
    return None if len(np.unique(y)) < 2 else float(roc_auc_score(y, s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--saves", default=SAVES)
    ap.add_argument("--neut_dir", default=os.path.expanduser("~/trustreview/out/t75_probs"))
    ap.add_argument("--t44", default=os.path.expanduser("~/trustreview/out/t44_t45.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--boot_seed", type=int, default=20260923)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    fps = fp_tokens(df)
    has_fp = np.array([any(t in set(TOK.findall(x)) for t in fps)
                       for x in df["review"].fillna("").astype(str)])
    paper = df["Paper_id"].values
    y_all = df["label"].values
    print('Fingerprint words: %d, hits: %d rows' % (len(fps), int(has_fp.sum())))

    thr = {}
    if os.path.exists(a.t44):
        with open(a.t44, encoding="utf-8") as fh:
            cells = json.load(fh)["cells"]
        for k in cells:
            if "allfake_paper" in k and "val_thr_per_seed" in cells[k]:
                for s, t in cells[k]["val_thr_per_seed"].items():
                    thr[int(s)] = float(t)
                break
    print('Frozen thresholds (from T4.4 validation set selection, key=seed):', thr)

    # run directory -> always read seed from each run's own run_args.json (do not guess from the directory number)
    seed_of = {}
    for d in M4:
        ra = os.path.join(a.saves, d, "run_args.json")
        with open(ra, encoding="utf-8") as fh:
            seed_of[d] = int(json.load(fh)["seed"])
    print('run→seed:', seed_of)

    # ---- Read per-node probabilities for both arms
    # Raw arm: test_predictions.npz in the run directory (node_id + prob[:,1] = fake probability)
    # neut arm: t44_score.py output (one-dimensional prob for the whole library + row_id + three-side masks), aligned by row_id
    orig, neut, test_ids = {}, {}, None
    val_prob_neut, val_id_neut = None, None
    for d in M4:
        z = np.load(os.path.join(a.saves, d, "test_predictions.npz"))
        orig[d] = (z["node_id"], z["prob"][:, 1], z["label"])
        assert int((y_all[z["node_id"]] != z["label"]).sum()) == 0, 'Label does not match CSV (%s)' % d
        if test_ids is None:
            test_ids = z["node_id"]
        else:
            assert np.array_equal(test_ids, z["node_id"]), 'test node set mismatch'
        p = os.path.join(a.neut_dir, "neut__%s.npz" % d)
        if not os.path.exists(p):
            print('!! Missing', p)
            continue
        nz = np.load(p)
        pr_all, rid = nz["prob"], nz["row_id"]
        assert len(rid) == len(df), 'neut arm row count does not match the CSV'
        pos = {int(v): i for i, v in enumerate(rid)}
        idx = np.array([pos[int(v)] for v in test_ids])
        neut[d] = pr_all[idx]
        if val_prob_neut is None:
            mv = nz["mask_val"]
            val_prob_neut, val_id_neut = pr_all[mv], rid[mv]
            # Direction self-check: the 1D prob should be the probability of being judged fake
            au = auroc(y_all[rid], pr_all)
            print('neut arm full-database AUC (positive class = fake) = %.4f (>0.5 means prob is the probability of being fake)' % au)
            res_dir = au
    print('number of usable runs for the neut arm %d' % len(neut))

    sub = has_fp[test_ids]
    y = y_all[test_ids]
    pap = paper[test_ids]
    n_fp = int(sub.sum())
    print('test set %d rows, of which fingerprint rows %d rows, fingerprint row true/false distribution %s'
          % (len(test_ids), n_fp, dict(collections.Counter(y[sub]))))

    seeds = [int(d) for d in M4 if d in neut]
    res = {"n_fingerprint_tokens": len(fps), "fingerprint_tokens": fps,
           "n_test_rows": int(len(test_ids)), "n_fingerprint_rows": n_fp,
           "thresholds": thr, "seeds": seeds, "per_seed": [], "equivalence_bound": BOUND}

    order = np.argsort(test_ids)
    for d in [x for x in M4 if x in neut]:
        s = seed_of[d]
        t = thr.get(s)
        nid, po, lab = orig[d]
        pn = neut[d]
        rec = {"run": d, "seed": s, "val_thr": t}
        if t is not None:
            rec["det_orig_fp"] = float((po[sub] >= t).mean())
            rec["det_neut_fp"] = float((pn[sub] >= t).mean())
            rec["det_delta_fp"] = rec["det_neut_fp"] - rec["det_orig_fp"]
            m = ~sub
            rec["fpr_orig_rest"] = float((po[m & (lab == 0)] >= t).mean())
            rec["fpr_neut_rest"] = float((pn[m & (lab == 0)] >= t).mean())
        # AUROC: fingerprint rows (all fake) against all test real rows
        m = sub | (lab == 0)
        rec["auroc_fp_orig"] = auroc(lab[m], po[m])
        rec["auroc_fp_neut"] = auroc(lab[m], pn[m])
        rec["auroc_fp_delta"] = (rec["auroc_fp_neut"] - rec["auroc_fp_orig"]
                                 if rec["auroc_fp_neut"] and rec["auroc_fp_orig"] else None)
        rec["auroc_all_orig"] = auroc(lab, po)
        rec["auroc_all_neut"] = auroc(lab, pn)
        rec["auroc_all_delta"] = rec["auroc_all_neut"] - rec["auroc_all_orig"]
        res["per_seed"].append(rec)

    def agg(key):
        v = [r[key] for r in res["per_seed"] if r.get(key) is not None]
        return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                "n": len(v)}

    res["summary"] = {k: agg(k) for k in
                      ["det_orig_fp", "det_neut_fp", "det_delta_fp",
                       "auroc_fp_orig", "auroc_fp_neut", "auroc_fp_delta",
                       "auroc_all_orig", "auroc_all_neut", "auroc_all_delta"]}

    # Paired interval on the fingerprint rows (paper-level cluster bootstrap; recompute the mean per seed, then take the interval)
    if n_fp > 0:
        rng = np.random.default_rng(a.boot_seed)
        pap_sub = pap[sub]                      # Cluster using only papers that have fingerprint rows
        papers = np.unique(pap_sub)
        idx_by_paper = {p: np.where(pap_sub == p)[0] for p in papers}
        used = [x for x in M4 if x in neut]
        d_orig = np.array([(orig[d][1][sub] >= thr.get(seed_of[d], 0.5)) for d in used], dtype=float)
        d_neut = np.array([(neut[d][sub] >= thr.get(seed_of[d], 0.5)) for d in used], dtype=float)
        diffs = []
        for _ in range(a.n_boot):
            pick = rng.choice(papers, size=len(papers), replace=True)
            rows = np.concatenate([idx_by_paper[p] for p in pick])
            if len(rows) == 0:
                continue
            diffs.append(d_neut[:, rows].mean() - d_orig[:, rows].mean())
        if diffs:
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            res["det_delta_ci_by_paper"] = [float(lo), float(hi)]
            res["n_boot_used"] = len(diffs)
            res["n_papers_in_subset"] = int(len(papers))
            res["n_negatives_in_subset_auroc"] = int((y[sub] == 0).sum())

    # Interpretation
    s = res["summary"]
    dd = s["det_delta_fp"]["mean"]
    ad = s["auroc_fp_delta"]["mean"]
    if ad > BOUND:
        verdict = 'Superior (even better after removing template words)'
    elif ad < -BOUND:
        verdict = 'Uncertain (drop exceeds equivalence bound)'
    else:
        verdict = 'equivalent (basically unchanged after removing template words)'
    res["verdict_auroc_fp"] = verdict
    res["note"] = ('Frozen protocol: the threshold is shared by both arms using the value selected on the validation set in T4.4; the model is not retrained.'
                   'Fingerprint-row AUC = fingerprint rows (all fake) vs all test real rows;'
                   "Intervals use the paper's clustered bootstrap.")
    res["neut_direction_check_auroc_all"] = res_dir
    # Secondary metric: if the threshold is re-selected on the neut arm's validation set, where does the threshold drift to and how much does the test set differ
    if val_prob_neut is not None and val_id_neut is not None:
        yv = y_all[val_id_neut]
        grid = np.arange(0.05, 0.951, 0.01)
        accs = [float(((val_prob_neut >= t) == (yv == 1)).mean()) for t in grid]
        res["neut_val_selected_thr"] = float(grid[int(np.argmax(accs))])
        res["neut_val_best_acc"] = float(np.max(accs))

    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print('Fingerprint-row detection rate: raw %.4f → template words removed %.4f (Δ %+.4f, interval %s)'
          % (s["det_orig_fp"]["mean"], s["det_neut_fp"]["mean"], dd,
             res.get("det_delta_ci_by_paper")))
    print('Fingerprint-row AUC: raw %.4f → template words removed %.4f (Δ %+.4f)'
          % (s["auroc_fp_orig"]["mean"], s["auroc_fp_neut"]["mean"], ad))
    print('Full-test AUC: original %.4f → template words removed %.4f (Δ %+.4f)'
          % (s["auroc_all_orig"]["mean"], s["auroc_all_neut"]["mean"],
             s["auroc_all_delta"]["mean"]))
    print('Reading:', verdict)
    print('Write out', a.out)


if __name__ == "__main__":
    main()
