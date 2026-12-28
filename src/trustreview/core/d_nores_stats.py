# Statistics for the Group D relation ablation on the paper's original configuration base (three graph types + no residual).
# Protocol matches p2_stats.py (cluster bootstrap by paper 1,000 times; within each replicate, recompute AUROC per seed and then average).
# Use only runs with patience == 50: the arm labels in index_runs.py do not include patience,
# The patience-500 robustness run gets the same arm name (M0|3t / M0|3t|nores), so it mixes in unless filtered.
# Usage (server, working dir ~/trustreview/proj):
#   python d_nores_stats.py --index ~/trustreview/results/p3_run_index_full.tsv \
#       --out ~/trustreview/results/d_nores_stats.json --n_boot 1000

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
from sklearn.metrics import roc_auc_score

from p2_stats import load_test_pred, paper_of_review

DS = "all_3type_paper"
BASE_RES = "M0|3t"
BASE_NORES = "M0|3t|nores"
ABL = ["no_ewrite", "no_eabout", "no_ereview"]
EQUIV = 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = defaultdict(dict)
    for r in csv.DictReader(open(args.index, encoding="utf-8"), delimiter="\t"):
        if (r.get("dataset") or "") != DS or (r.get("status") or "") != "done":
            continue
        if int(r.get("patience") or 50) != 50:          # Use only patience 50; exclude the robustness runs
            continue
        runs[r["arm"]][int(r["seed"])] = r["dir"]
    print('Arm and seed: %s' % {k: sorted(v) for k, v in sorted(runs.items())})

    cache = {}

    def preds(arm, seed):
        key = (arm, seed)
        if key not in cache:
            cache[key] = load_test_pred(runs[arm][seed])
        return cache[key]

    por = paper_of_review(DS)
    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": DS,
           "note": "Group D relation ablation: compare once each on the paper's original configuration base (three graph types + no residual) and the main-spec base (three graph types + residual);"
                   'Only use runs with patience=50', "comparisons": []}

    todo = []
    for arm in ABL:
        todo.append((BASE_NORES, "%s|%s" % (BASE_NORES, arm), 'No-residual base: remove %s' % arm))
        todo.append((BASE_RES, "%s|%s" % (BASE_RES, arm), 'Has residual base: remove %s' % arm))

    for b_arm, a_arm, question in todo:
        if a_arm not in runs or b_arm not in runs:
            print('[skip] missing arm %s or %s' % (a_arm, b_arm))
            out["comparisons"].append({"a": a_arm, "b": b_arm, "question": question, "status": 'Missing arm'})
            continue
        seeds = sorted(set(runs[a_arm]) & set(runs[b_arm]))
        nid0, _, label0 = preds(b_arm, seeds[0])
        groups = por[nid0]
        uniq = np.unique(groups)
        idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
        full_a, full_b = [], []
        for s in seeds:
            _, p_a, y_a = preds(a_arm, s)
            _, p_b, y_b = preds(b_arm, s)
            if not (np.array_equal(y_a, y_b)):
                raise SystemExit('test set labels of seed %d are inconsistent' % s)
            full_a.append(roc_auc_score(y_a, p_a))
            full_b.append(roc_auc_score(y_b, p_b))
        rng = np.random.RandomState(args.seed)
        diffs = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by_group[g] for g in pick])
            if len(np.unique(label0[idx])) < 2:
                continue
            ra, rb = [], []
            for s in seeds:
                _, p_a, y_a = preds(a_arm, s)
                _, p_b, _ = preds(b_arm, s)
                ra.append(roc_auc_score(y_a[idx], p_a[idx]))
                rb.append(roc_auc_score(y_a[idx], p_b[idx]))
            diffs.append(float(np.mean(ra) - np.mean(rb)))
        diffs = np.array(diffs)
        lo, hi = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
        diff = float(np.mean(full_a) - np.mean(full_b))
        verdict = ('Interval falls entirely within ±0.01 (equivalent)' if lo >= -EQUIV and hi <= EQUIV
                   else ('Difference is positive and exceeds +0.01' if lo > EQUIV
                         else ('Difference is negative and exceeds -0.01' if hi < -EQUIV else 'Interval crosses the equivalence bound')))
        rec = {"a": a_arm, "b": b_arm, "question": question, "status": "ok", "seeds": seeds,
               "auc_a": round(float(np.mean(full_a)), 6), "auc_b": round(float(np.mean(full_b)), 6),
               "diff": round(diff, 6), "ci95": [round(lo, 6), round(hi, 6)],
               "verdict_vs_equiv": verdict,
               "per_seed": [[int(s), round(float(x), 6), round(float(y), 6), round(float(x - y), 6)]
                            for s, x, y in zip(seeds, full_a, full_b)]}
        out["comparisons"].append(rec)
        print("  %-38s AUROC %.4f vs %.4f  diff=%+.4f [%+.4f, %+.4f]  %s"
              % (question, rec["auc_a"], rec["auc_b"], diff, lo, hi, verdict))

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
