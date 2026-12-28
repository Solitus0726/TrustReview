# Interval supplement for T6.5 (the acceptance clause requires "sample sizes and intervals both present").
# p6_analysis.py gives the T6.5 point estimate (AUC computed after concatenating OOF predictions), but no interval;
# This script adds 95% intervals for three key comparisons via paper-level cluster bootstrap:
# 1 v1 internal M4 − M0 (two definitions: within-paper pairing and LLM rows)
# 2 v1 − v2 (same arm, information loss; the test rows of both versions are identical and can be paired), once for M4 and once for M0
# Usage (server, working dir ~/trustreview/proj):
#   python t65_ci.py --out ~/trustreview/results/t65_ci.json

import argparse
import glob
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EQUIV = 0.01
ARMS = {"M0": ("none", ""), "M1": ("feat_all.npz", "z"),
        "M4": ("feat_all.npz", "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3")}
COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"


def arm_of(a):
    ef = os.path.basename(str(a.get("edge_feature") or "none"))
    cols = (a.get("edge_feature_cols") or "").strip()
    for k, (f, c) in ARMS.items():
        if ef == f and cols == c:
            return k
    return None


def oof(prefix):
    # Concatenate the out-of-fold predictions of the 5 folds for that version: node_id is the review node index == CSV row number, so the figure need not be read (the figure has been deleted by the driver)
    rows, probs, labs = defaultdict(list), defaultdict(list), defaultdict(list)
    for d in sorted(glob.glob("saves/MECCH/%s*/[0-9]*" % prefix)):
        rp, ra, tp = (os.path.join(d, x) for x in ("result.txt", "run_args.json", "test_predictions.npz"))
        if not all(os.path.exists(x) for x in (rp, ra, tp)):
            continue
        a = json.load(open(ra, encoding="utf-8"))
        if int(a.get("n_epochs", 0) or 0) < 10:
            continue
        arm = arm_of(a)
        if arm is None:
            continue
        z = np.load(tp, allow_pickle=False)
        p = z["prob"].astype(np.float64)
        rows[arm].append(z["node_id"].astype(np.int64))
        probs[arm].append(p[:, 1] if p.ndim == 2 else p)
        labs[arm].append(z["label"].ravel().astype(np.int64))
    out = {}
    for arm in rows:
        r = np.concatenate(rows[arm])
        assert len(np.unique(r)) == len(r), '%s/%s out-of-fold predictions have duplicate rows' % (prefix, arm)
        out[arm] = {"row": r, "prob": np.concatenate(probs[arm]), "label": np.concatenate(labs[arm])}
    return out


def boot(y, pa, pb, papers, n_boot=1000, seed=0):
    base = float(roc_auc_score(y, pb) - roc_auc_score(y, pa))
    uniq = np.unique(papers)
    grp = {p: np.where(papers == p)[0] for p in uniq}
    rng = np.random.RandomState(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.randint(0, len(uniq), len(uniq))
        idx = np.concatenate([grp[uniq[j]] for j in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        reps.append(float(roc_auc_score(yy, pb[idx]) - roc_auc_score(yy, pa[idx])))
    reps = np.array(reps)
    lo, hi = float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
    verdict = ('Superior' if lo > EQUIV else ('equivalent' if (lo >= -EQUIV and hi <= EQUIV) else
                                         ('Worse' if hi < -EQUIV else 'Uncertain')))
    return {"delta": round(base, 6), "ci95_by_paper": [round(lo, 6), round(hi, 6)],
            "n_boot_used": int(reps.size), "verdict": verdict,
            "n_rows": int(len(y)), "n_papers": int(len(uniq))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    pap = df.Paper_id.to_numpy()
    src = df["source"].astype(str).to_numpy()
    lab = df["label"].astype(int).to_numpy()

    out = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "note": 'T6.5 interval supplement: cluster bootstrap by paper 1000 times; node_id == CSV row number (do not read graph)',
           "comparisons": {}}

    for prefix, ver in (("p6_t65_v1_fold", "v1"), ("p6_t65_v2_fold", "v2")):
        d = oof(prefix)
        if not d:
            out["comparisons"][ver] = {"status": 'No run'}
            continue
        ref = d["M4"]["row"]
        for arm in d:
            assert np.array_equal(d[arm]["row"], ref), '%s test rows inconsistent across arms' % ver
        # Take only the LLM rows of paired papers
        is_llm = (src[ref] == "LLM") & np.isin(pap[ref], np.unique(pap[ref]))
        y = d["M4"]["label"]
        papers = pap[ref]
        rec = {"n_oof_rows": int(len(ref)), "n_papers": int(len(np.unique(papers))),
               "n_llm_rows": int(is_llm.sum()),
               "m4_vs_m0_llm": boot(y[is_llm], d["M0"]["prob"][is_llm], d["M4"]["prob"][is_llm],
                                    papers[is_llm], args.n_boot),
               "m4_vs_m0_all_rows": boot(y, d["M0"]["prob"], d["M4"]["prob"], papers, args.n_boot),
               "m4_auc_llm": round(float(roc_auc_score(y[is_llm], d["M4"]["prob"][is_llm])), 6),
               "m0_auc_llm": round(float(roc_auc_score(y[is_llm], d["M0"]["prob"][is_llm])), 6)}
        out["comparisons"][ver] = rec
        print('[%s] out-of-fold %d rows / %d papers / LLM rows %d' % (ver, rec["n_oof_rows"], rec["n_papers"], rec["n_llm_rows"]))
        for k in ("m4_vs_m0_llm", "m4_vs_m0_all_rows"):
            r = rec[k]
            print('   %-16s M4−M0 = %+.4f [%+.4f, %+.4f] interpretation %s' %
                  (k, r["delta"], r["ci95_by_paper"][0], r["ci95_by_paper"][1], r["verdict"]))

    # v1 − v2 (same arm, same test rows, pairable)
    v1, v2 = out["comparisons"].get("v1"), out["comparisons"].get("v2")
    if v1 and v2 and "status" not in v1 and "status" not in v2:
        d1, d2 = oof("p6_t65_v1_fold"), oof("p6_t65_v2_fold")
        for arm in ("M0", "M4"):
            assert np.array_equal(d1[arm]["row"], d2[arm]["row"]), 'The test rows of the two versions of %s are inconsistent' % arm
            r = d1[arm]["row"]
            is_llm = src[r] == "LLM"
            y = d1[arm]["label"]
            key = "v1_minus_v2_%s_llm" % arm
            out["comparisons"][key] = boot(y[is_llm], d2[arm]["prob"][is_llm], d1[arm]["prob"][is_llm],
                                           pap[r][is_llm], args.n_boot)
            q = out["comparisons"][key]
            print('[%s] v1−v2 = %+.4f [%+.4f, %+.4f] interpretation %s (information loss)'
                  % (arm, q["delta"], q["ci95_by_paper"][0], q["ci95_by_paper"][1], q["verdict"]))
        out["versions_same_test_rows"] = True

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
