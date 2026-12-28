# Paired comparison of the two arms (used by T4.3; also reusable for other "same graph, same split, only feature columns changed" comparisons).
# Protocol matches P2/P3: use only test-side per-node probabilities; compute ΔAUROC per seed, then cluster bootstrap by paper
# (recompute AUROC per seed within each replicate, then average, including seed variance) to give a 95% interval.
# Interpretation uses the ±0.01 equivalence bound from the experiment plan: interval entirely > +0.01 is "superior"; entirely within [-0.01, +0.01] is "equivalent"; otherwise "inconclusive".
# Usage (server, working dir ~/trustreview/proj):
#   python arm_pair.py --dataset all_2type_paper \
#       --a_feat data/arm_weights/feat_sem_all.npz --a_cols z,sem_gap --a_name M5 \
#       --b_feat data/arm_weights/feat_sem_all.npz --b_cols z,sem_gap,sem_spread --b_name T43 \
#       --out ~/trustreview/results/t43_pair.json

import argparse
import glob
import json
import os
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EQUIV = 0.01


def find_runs(save_root, dataset, feat_base, cols):
    out = []
    for d in sorted(glob.glob(os.path.join(save_root, dataset, "*")), key=lambda p: int(os.path.basename(p))):
        ra, rp = os.path.join(d, "run_args.json"), os.path.join(d, "test_predictions.npz")
        if not (os.path.exists(ra) and os.path.exists(rp)):
            continue
        with open(ra, encoding="utf-8") as fh:
            a = json.load(fh)
        if os.path.basename(str(a.get("edge_feature") or "")) != feat_base:
            continue
        if (a.get("edge_feature_cols") or "").strip() != cols:
            continue
        if not bool(a.get("residual", True)):
            continue
        out.append((int(a.get("seed", -1)), os.path.basename(d)))
    return out


def load_pred(d):
    z = np.load(os.path.join(d, "test_predictions.npz"), allow_pickle=False)
    p = z["prob"].astype(np.float64)
    if p.ndim == 2:
        p = p[:, 1]
    return z["node_id"].astype(np.int64), p, z["label"].ravel().astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--save_root", default="saves/MECCH")
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--a_feat", required=True)
    ap.add_argument("--a_cols", required=True)
    ap.add_argument("--a_name", default="A")
    ap.add_argument("--b_feat", required=True)
    ap.add_argument("--b_cols", required=True)
    ap.add_argument("--b_name", default="B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    paper_of_row = df.Paper_id.astype(str).to_numpy()
    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    row_of_node = glist[0].nodes["review"].data["row_id"].numpy().astype(np.int64)

    ra = find_runs(args.save_root, args.dataset, os.path.basename(args.a_feat), args.a_cols)
    rb = find_runs(args.save_root, args.dataset, os.path.basename(args.b_feat), args.b_cols)
    print('%s matched %d runs: %s' % (args.a_name, len(ra), ra))
    print('%s matched %d runs: %s' % (args.b_name, len(rb), rb))
    if not ra or not rb:
        raise SystemExit('Runs with no hits in a certain arm')

    A = {s: load_pred(os.path.join(args.save_root, args.dataset, n)) for s, n in ra}
    B = {s: load_pred(os.path.join(args.save_root, args.dataset, n)) for s, n in rb}
    seeds = sorted(set(A) & set(B))
    if not seeds:
        print('!! The two arms have no overlapping seeds; only their respective means can be given (not pairable)')
    ref = A[seeds[0]][0] if seeds else None
    for s in seeds:
        assert np.array_equal(A[s][0], B[s][0]), 'test nodes of the two arms of seed %d are inconsistent' % s
        assert np.array_equal(A[s][0], ref), 'test nodes of seed %d and seed %d are inconsistent' % (s, seeds[0])

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "a": {"name": args.a_name, "feat": args.a_feat, "cols": args.a_cols, "runs": ra},
           "b": {"name": args.b_name, "feat": args.b_feat, "cols": args.b_cols, "runs": rb},
           "paired_seeds": seeds, "equivalence_bound": EQUIV}
    y = A[seeds[0]][2] if seeds else None
    papers = np.unique(paper_of_row[row_of_node[ref]]) if ref is not None else None
    grp = {p: np.where(paper_of_row[row_of_node[ref]] == p)[0] for p in papers} if ref is not None else {}

    if seeds:
        a_au = {s: float(roc_auc_score(y, A[s][1])) for s in seeds}
        b_au = {s: float(roc_auc_score(y, B[s][1])) for s in seeds}
        d = [b_au[s] - a_au[s] for s in seeds]
        rng = np.random.RandomState(0)
        reps = []
        for _ in range(args.n_boot):
            pick = rng.randint(0, len(papers), len(papers))
            idx = np.concatenate([grp[papers[j]] for j in pick])
            yy = y[idx]
            if yy.min() == yy.max():
                continue
            reps.append(float(np.mean([roc_auc_score(yy, B[s][1][idx]) - roc_auc_score(yy, A[s][1][idx])
                                       for s in seeds])))
        lo, hi = float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
        n_pos = int(sum(1 for x in d if x > 0))
        need = {10: 8, 5: 4, 3: 2}.get(len(seeds), max(2, int(np.ceil(0.8 * len(seeds)))))
        seed_ok = max(n_pos, len(seeds) - n_pos) >= need
        if lo > EQUIV:
            verdict = 'Superior'
        elif lo >= -EQUIV and hi <= EQUIV:
            verdict = 'equivalent'
        elif hi < -EQUIV:
            verdict = 'Worse (negative beyond the equivalence bound)'
        else:
            verdict = 'Uncertain'
        if not seed_ok and verdict in ('Superior', 'Worse (negative beyond the equivalence bound)'):
            verdict = 'Uncertain (interval sufficient but insufficient number of seed directions)'
        out.update({"n_test_rows": int(len(y)), "n_test_papers": int(len(papers)),
                    "a_auroc_per_seed": {str(s): round(a_au[s], 6) for s in seeds},
                    "b_auroc_per_seed": {str(s): round(b_au[s], 6) for s in seeds},
                    "a_auroc_mean": round(float(np.mean(list(a_au.values()))), 6),
                    "b_auroc_mean": round(float(np.mean(list(b_au.values()))), 6),
                    "delta_per_seed": [round(x, 6) for x in d],
                    "delta_mean": round(float(np.mean(d)), 6),
                    "delta_ci95_by_paper": [round(lo, 6), round(hi, 6)],
                    "n_boot_used": len(reps),
                    "n_seed_delta_positive": n_pos, "seed_rule_required": need,
                    "seed_rule_met": bool(seed_ok),
                    "verdict": verdict,
                    "verdict_note": 'Equivalence bound ±0.01; %(a)s is the baseline, Δ = %(b)s − %(a)s;'
                                    'seed rule %(n)d→≥%(k)d same direction' % {"a": args.a_name, "b": args.b_name,
                                                                     "n": len(seeds), "k": need}})
        print('%s %.4f  vs  %s %.4f   Δ=%+.4f [%+.4f, %+.4f]  seeds same direction %d/%d (need ≥%d)  → %s'
              % (args.a_name, out["a_auroc_mean"], args.b_name, out["b_auroc_mean"],
                 out["delta_mean"], lo, hi, max(n_pos, len(seeds) - n_pos), len(seeds), need, verdict))
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
