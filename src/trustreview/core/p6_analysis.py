# P6 summary: read the runs under `saves/MECCH/p6_*` and test_predictions.npz, produce the four tables T6.1/T6.2/T6.4/T6.5.
# Protocol:
# * AUROC always uses per-node probabilities on the test side; across seeds report mean ± std;
# * Comparisons with the main definition use "per-arm, per-seed pairing" and then intervals (T6.1/T6.2/T6.4);
# * T6.5 is OOF: concatenate the out-of-fold predictions of the 5 folds to get LLM row predictions for all 796 paired papers, then run the within-paper paired analysis;
# * Verdicts use the three-way scheme (superior/equivalent/inconclusive) with an equivalence bound of ±0.01.
# Usage (server, working dir ~/trustreview/proj):
#   python p6_analysis.py --out ~/trustreview/results/p6_analysis.json

import argparse
import glob
import json
import os
from collections import defaultdict
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EQUIV = 0.01
ARMS = {"M0": ("none", ""), "M1": ("feat_all.npz", "z"), "M4": ("feat_all.npz", "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3")}


def arm_of(a):
    ef = os.path.basename(str(a.get("edge_feature") or "none"))
    cols = (a.get("edge_feature_cols") or "").strip()
    for k, (f, c) in ARMS.items():
        if ef == f and cols == c:
            return k
    return None


def collect(prefix):
    # Scan all completed runs under saves/MECCH/<prefix>*: (dataset, arm, seed) -> (dir, auroc, pred)
    out = defaultdict(dict)
    for d in sorted(glob.glob("saves/MECCH/%s*/[0-9]*" % prefix)):
        ds = os.path.basename(os.path.dirname(d))
        ra, rp, tp = (os.path.join(d, x) for x in ("run_args.json", "result.txt", "test_predictions.npz"))
        if not (os.path.exists(ra) and os.path.exists(rp) and os.path.exists(tp)):
            continue
        try:
            a = json.load(open(ra, encoding="utf-8"))
        except Exception:
            continue
        if int(a.get("n_epochs", 0) or 0) < 10:
            continue
        arm = arm_of(a)
        if arm is None:
            continue
        z = np.load(tp, allow_pickle=False)
        p = z["prob"].astype(np.float64)
        p = p[:, 1] if p.ndim == 2 else p
        out[ds][(arm, int(a.get("seed", -1)))] = {
            "dir": d, "auroc": float(roc_auc_score(z["label"].ravel().astype(int), p)),
            "node_id": z["node_id"].astype(np.int64), "prob": p,
            "label": z["label"].ravel().astype(np.int64)}
    return out


def ms(vals):
    v = np.array(vals, float)
    return {"n": int(v.size), "mean": round(float(v.mean()), 6),
            "sd": round(float(v.std(ddof=1)), 6) if v.size > 1 else None,
            "min": round(float(v.min()), 6), "max": round(float(v.max()), 6),
            "range": round(float(v.max() - v.min()), 6), "per_seed": [round(float(x), 6) for x in v]}


def pair_delta(ds, A, B, pap_test, n_boot=1000):
    # Per-seed paired difference between the two arms within the same dataset; intervals use paper cluster bootstrap (recompute per seed within each replicate, then average)
    seeds = sorted(set(s for (a, s) in ds if a == A) & set(s for (a, s) in ds if a == B))
    if not seeds:
        return None
    y = ds[(A, seeds[0])]["label"]
    nid = ds[(A, seeds[0])]["node_id"]
    for s in seeds:
        assert np.array_equal(ds[(A, s)]["node_id"], nid), 'Test nodes differ across seeds'
    pa = [ds[(A, s)]["prob"] for s in seeds]
    pb = [ds[(B, s)]["prob"] for s in seeds]
    d = [float(roc_auc_score(y, pb[i]) - roc_auc_score(y, pa[i])) for i in range(len(seeds))]
    uniq = np.unique(pap_test)
    grp = {p: np.where(pap_test == p)[0] for p in uniq}
    rng = np.random.RandomState(0)
    reps, skipped, err = [], 0, None
    for _ in range(n_boot):
        pick = rng.randint(0, len(uniq), len(uniq))
        idx = np.concatenate([grp[uniq[j]] for j in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            skipped += 1
            continue
        try:
            reps.append(float(np.mean([roc_auc_score(yy, pb[i][idx]) - roc_auc_score(yy, pa[i][idx])
                                       for i in range(len(seeds))])))
        except Exception as exc:      # Do not let bootstrap silently become empty
            err = "%s: %s" % (type(exc).__name__, exc)
            break
    reps = np.array(reps)
    n_pos = int(sum(1 for x in d if x > 0))
    need = {10: 8, 5: 4, 3: 2}.get(len(seeds), max(2, int(np.ceil(0.8 * len(seeds)))))
    lo, hi = (float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))) if reps.size else (None, None)
    if lo is None:
        verdict = 'Insufficient samples'
    elif lo > EQUIV:
        verdict = 'Superior'
    elif lo >= -EQUIV and hi <= EQUIV:
        verdict = 'equivalent'
    elif hi < -EQUIV:
        verdict = 'Worse'
    else:
        verdict = 'Uncertain'
    if verdict in ('Superior', 'Worse') and max(n_pos, len(seeds) - n_pos) < need:
        verdict = 'Uncertain (insufficient number of seed directions)'
    return {"n_seed": len(seeds), "delta_mean": round(float(np.mean(d)), 6),
            "delta_per_seed": [round(x, 6) for x in d], "n_seed_positive": n_pos,
            "seed_rule_required": need, "ci95_by_paper": [round(lo, 6) if lo is not None else None,
                                                          round(hi, 6) if hi is not None else None],
            "n_boot_used": int(reps.size), "n_boot_skipped_single_class": skipped,
            "bootstrap_error": err,
            "n_test_rows": int(len(y)), "n_test_papers": int(len(uniq)),
            "test_label_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
            "verdict": verdict}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--main_probs", default=os.path.expanduser("~/trustreview/results/p2_probs"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    pap = df.Paper_id.to_numpy()
    src = df["source"].astype(str).to_numpy()
    lab = df["label"].astype(int).to_numpy()

    R = {"created_at": datetime.now().isoformat(timespec="seconds"),
         "equivalence_bound": EQUIV,
         "note": "Everything other than zero-retraining (T6.1/T6.2/T6.4/T6.5) is aggregated by this script from the run's test_predictions.npz"}

    # --- T6.1 / T6.2 / T6.4 ---
    for key, prefix, title in (("T6_1_kfold", "p6_t61_fold", 'Grouped 5-fold'),
                               ("T6_2_source", "p6_t62_source", 'Source group split'),
                               ("T6_4_row", "p6_t64_row", 'row-level split')):
        data = collect(prefix)
        if not data:
            R[key] = {"status": 'no run yet (batch not finished)'}
            continue
        rec = {"title": title, "datasets": {}}
        for ds in sorted(data):
            arms = defaultdict(list)
            for (arm, seed), v in data[ds].items():
                arms[arm].append(v["auroc"])
            rec["datasets"][ds] = {a: ms(v) for a, v in sorted(arms.items())}
            # Test-side paper array: node_id is the review node index, and node index == CSV row number
            # (build_merged_graph adds review nodes in CSV row order; row_id == arange has been verified one by one on the fold graphs and the main graph).
            # This deliberately does not read the graph: the driver deletes the graph after finishing a config, and reading it would make the summary fail mid-batch.
            anyv = next(iter(data[ds].values()))
            pap_test = pap[anyv["node_id"]]
            if "M0" in arms and "M4" in arms:
                rec["datasets"][ds]["delta_M4_minus_M0"] = pair_delta(data[ds], "M0", "M4", pap_test)
            if "M0" in arms and "M1" in arms:
                rec["datasets"][ds]["delta_M1_minus_M0"] = pair_delta(data[ds], "M0", "M1", pap_test)
        # The fold interval for the 50% split
        if key == "T6_1_kfold" and len(rec["datasets"]) > 1:
            for arm in ("M0", "M4", "M1"):
                per = [rec["datasets"][d][arm]["mean"] for d in sorted(rec["datasets"]) if arm in rec["datasets"][d]]
                if len(per) > 1:
                    rec.setdefault("across_folds", {})[arm] = ms(per)
        R[key] = rec

    # --- T6.5: paired OOF ---
    t65 = {"title": 'Paired OOF (796 paired papers)', "versions": {}}
    paired = defaultdict(lambda: {"r": 0, "f": 0})
    for i in range(len(df)):
        if src[i] == "LLM":
            paired[pap[i]]["f" if lab[i] == 1 else "r"] += 1
    is_paired = np.array([p in paired and paired[p]["r"] > 0 and paired[p]["f"] > 0 for p in pap])
    for ver in (1, 2):
        data = collect("p6_t65_v%d_fold" % ver)
        if not data:
            t65["versions"]["v%d" % ver] = {"status": 'no run yet'}
            continue
        acc = {}
        for ds in sorted(data):
            for (arm, seed), v in data[ds].items():
                acc.setdefault(arm, []).append((ds, v))
        vrec = {"n_folds": len(data), "folds": sorted(data)}
        for arm, lst in sorted(acc.items()):
            # Out-of-fold prediction concatenation: node_id is the review node index, and the node index == CSV row number (same invariant as above, no figure read)
            rows, probs, labs = [], [], []
            for ds, v in lst:
                rows.append(v["node_id"])
                probs.append(v["prob"])
                labs.append(v["label"])
            row = np.concatenate(rows)
            pr = np.concatenate(probs)
            lb = np.concatenate(labs)
            assert len(np.unique(row)) == len(row), 'Out-of-fold predictions have duplicate rows; OOF assembly failed'
            m = is_paired[row]                      # All rows of the paired papers (including real reviews / concatenated fakes / LLM)
            is_llm_row = src[row] == "LLM"          # True LLM rows: the paired design in plan §5.7 targets this batch
            mm = m & is_llm_row
            rec = {"n_paired_paper_rows": int(m.sum()), "n_papers": int(len(np.unique(pap[row][m]))),
                   # Protocol correction: this item was earlier misnamed auroc_llm_rows; it is actually the AUC over "all rows of paired papers"
                   "auroc_paired_paper_all_rows": round(float(roc_auc_score(lb[m], pr[m])), 6),
                   "n_llm_rows": int(mm.sum()),
                   "auroc_llm_rows_only": round(float(roc_auc_score(lb[mm], pr[mm])), 6) if mm.sum() > 1 else None,
                   "n_llm_r": int((lb[mm] == 0).sum()), "n_llm_f": int((lb[mm] == 1).sum())}
            # Within-paper pairing: AUC of LLM-R vs LLM-F within the same paper (LLM rows only), then averaged across papers
            within = []
            for p in np.unique(pap[row][mm]):
                mmm = mm & (pap[row] == p)
                yy = lb[mmm]
                if len(np.unique(yy)) == 2:
                    within.append(float(roc_auc_score(yy, pr[mmm])))
            rec["within_paper_llm_auroc_mean"] = round(float(np.mean(within)), 6) if within else None
            rec["n_within_paper_obs"] = len(within)
            vrec[arm] = rec
        t65["versions"]["v%d" % ver] = vrec
    # Difference between the two versions = information loss
    if all("M4" in t65["versions"].get("v%d" % v, {}) for v in (1, 2)):
        a = t65["versions"]["v1"]["M4"]["auroc_paired_paper_all_rows"]
        b = t65["versions"]["v2"]["M4"]["auroc_paired_paper_all_rows"]
        t65["information_loss_v1_minus_v2_M4"] = round(a - b, 6)
        t65["note"] = ('v1 = main-protocol training set + remaining paired papers; v2 = trained only on paired papers.'
                       "The v1 − v2 difference is the information gain from 'also counting the main-protocol training set', and viewed the other way it is"
                       'Information loss from training only on paired papers. The test/val of both versions are exactly the same.')
    R["T6_5_paired_oof"] = t65

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print('=== Summary ===')
    for key in ("T6_1_kfold", "T6_2_source", "T6_4_row"):
        v = R.get(key, {})
        if "datasets" not in v:
            print("[%s] %s" % (key, v.get("status")))
            continue
        print("[%s] %s" % (key, v["title"]))
        for ds, d in v["datasets"].items():
            s = " ".join("%s %.4f" % (a, d[a]["mean"]) for a in ("M0", "M1", "M4") if a in d)
            print("   %-24s %s" % (ds, s))
        if "across_folds" in v:
            for a, m in v["across_folds"].items():
                print('   across folds %s: mean %.4f range %.4f [%.4f, %.4f]'
                      % (a, m["mean"], m["range"], m["min"], m["max"]))
    v = R.get("T6_5_paired_oof", {})
    for ver, d in (v.get("versions") or {}).items():
        if "M4" in d:
            print('[T6.5 %s] out-of-fold %d rows / %d papers / of which LLM rows %d | M4 all-rows AUC %.4f | LLM-rows AUC %s | within-paper LLM-pair AUC %s'
                  % (ver, d["M4"]["n_paired_paper_rows"], d["M4"]["n_papers"], d["M4"]["n_llm_rows"],
                     d["M4"]["auroc_paired_paper_all_rows"], d["M4"]["auroc_llm_rows_only"],
                     d["M4"]["within_paper_llm_auroc_mean"]))
    if "information_loss_v1_minus_v2_M4" in v:
        print('   v1 − v2 (M4) = %+.4f (information loss)' % v["information_loss_v1_minus_v2_M4"])
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
