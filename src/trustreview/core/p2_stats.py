# T2.3 confirmatory comparison statistics: paper-level cluster bootstrap 1,000 times, recompute per seed within each replicate then average (must not compute the scalar first).
# Criterion (plan §1.4 / §6.2, preregistered, not changeable):
# * The metric is fixed at AUROC; each arm of the confirmatory comparison uses 10 seeds.
# * Superior = same-sign seed count meets the bar (10→≥8, 5→≥4) + mean difference ≥ +0.01 + 95% interval excludes 0; equivalent = interval lies entirely within ±0.01;
# Otherwise = uncertain (always write "did not meet the preregistered criterion, direction X, interval Y").
# * The p value is the sign-flip proportion over replicates (two-sided); Holm correction applies to p; intervals are reported at the uncorrected 95% level.
# * p < 0.05 requires ≥ 951 of 1,000 replicates with the same sign (≤ 49 flips).
# Usage (server, working dir ~/trustreview/proj):
#   python p2_stats.py --index ~/trustreview/results/p2_run_index.tsv --dataset all_2type_paper \
#       --out ~/trustreview/results/t23_stats.json --n_boot 1000

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime

import dgl
import numpy as np
from sklearn.metrics import roc_auc_score

# Confirmatory comparisons (the 9 in plan §5.1; the 9th, M4 vs cheap fact-checking, belongs to P5/T5.3 and can be added later with --extra)
COMPARISONS = [("M4", "M0"), ("M4", "M1"), ("M4", "M2"), ("M3", "M2"), ("M3", "M1"),
               ("M2", "M0"), ("M4", "M6"), ("M4", "M7")]
EQUIV = 0.01


def load_test_pred(run_dir):
    z = np.load(os.path.join(run_dir, "test_predictions.npz"), allow_pickle=False)
    nid = z["node_id"].astype(np.int64)
    prob = np.asarray(z["prob"], dtype=np.float64)[:, 1]
    label = np.asarray(z["label"]).astype(np.int64).ravel()
    return nid, prob, label


def paper_of_review(dataset):
    glist, _ = dgl.load_graphs("data/%s/graph.bin" % dataset)
    g = glist[0]
    out = np.full(g.num_nodes("review"), -1, dtype=np.int64)
    p, r = g.edges(etype=("paper", "has", "review"))
    out[r.numpy().astype(np.int64)] = p.numpy().astype(np.int64)
    return out


def holm(pvals):
    # Holm correction: returns corrected p (input order preserved)
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default="", help="Extra comparison, in the form A:B (used for P5's cheap fact-check control; requires a run for that arm first)")
    args = ap.parse_args()

    runs = defaultdict(dict)
    with open(args.index, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r.get("dataset") or "") != args.dataset or (r.get("status") or "") != "done":
                continue
            runs[r["arm"]][int(r["seed"])] = r["dir"]

    cache = {}

    def preds(arm, seed):
        key = (arm, seed)
        if key not in cache:
            cache[key] = load_test_pred(runs[arm][seed])
        return cache[key]

    comparisons = list(COMPARISONS)
    for e in [x for x in args.extra.split(",") if x.strip()]:
        a, b = e.split(":")
        comparisons.append((a.strip(), b.strip()))

    por = paper_of_review(args.dataset)
    results = []
    for a_arm, b_arm in comparisons:
        seeds = sorted(set(runs.get(a_arm, {})) & set(runs.get(b_arm, {})))
        if len(seeds) < 3:
            print('[skip] %s vs %s: only %d common seeds' % (a_arm, b_arm, len(seeds)))
            continue
        nid0, _, label0 = preds(a_arm, seeds[0])
        groups = por[nid0]
        uniq = np.unique(groups)
        idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
        # Full point estimate (computed per seed, then averaged) and per-seed sign
        full_a, full_b, signs = [], [], []
        for s in seeds:
            nid_a, p_a, y_a = preds(a_arm, s)
            nid_b, p_b, y_b = preds(b_arm, s)
            if not (np.array_equal(nid_a, nid_b) and np.array_equal(y_a, y_b)):
                raise SystemExit('%s/%s seed %d test sets inconsistent' % (a_arm, b_arm, s))
            auc_a, auc_b = roc_auc_score(y_a, p_a), roc_auc_score(y_b, p_b)
            full_a.append(auc_a)
            full_b.append(auc_b)
            signs.append(auc_a - auc_b)
        signs = np.array(signs)
        diff_full = float(np.mean(full_a) - np.mean(full_b))
        rng = np.random.RandomState(args.seed)
        diffs = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by_group[g] for g in pick])
            if len(np.unique(label0[idx])) < 2:
                continue
            rep_a, rep_b = [], []
            for s in seeds:
                _, p_a, y_a = preds(a_arm, s)
                _, p_b, _ = preds(b_arm, s)
                rep_a.append(roc_auc_score(y_a[idx], p_a[idx]))
                rep_b.append(roc_auc_score(y_a[idx], p_b[idx]))
            diffs.append(float(np.mean(rep_a) - np.mean(rep_b)))
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        n_pos = int((diffs > 0).sum())
        p_two = float(2 * min(n_pos, len(diffs) - n_pos) / len(diffs))
        n_seed_pos = int((signs > 0).sum())
        need = 8 if len(seeds) >= 10 else (4 if len(seeds) >= 5 else max(2, len(seeds) - 1))
        verdict = 'Uncertain'
        if n_seed_pos >= need and diff_full >= EQUIV and lo > 0:
            verdict = 'Superior'
        elif lo > -EQUIV and hi < EQUIV:
            verdict = 'equivalent'
        results.append({"a": a_arm, "b": b_arm, "n_seeds": len(seeds), "seeds": seeds,
                        "auc_a_mean": float(np.mean(full_a)), "auc_b_mean": float(np.mean(full_b)),
                        "diff_mean": diff_full, "ci95": [float(lo), float(hi)],
                        "n_boot_used": int(len(diffs)), "p_two_sided": p_two,
                        "n_boot_positive": n_pos, "seed_diff_signs": [float(x) for x in signs],
                        "n_seed_positive": n_seed_pos, "seed_positive_needed": need,
                        "verdict": verdict})
        print('%-4s vs %-4s: ΔAUROC %+.4f [%+.4f, %+.4f] | per-seed positive %d/%d (need %d) | p=%.3f | **%s**'
              % (a_arm, b_arm, diff_full, lo, hi, n_seed_pos, len(seeds), need, p_two, verdict))

    pvals = [r["p_two_sided"] for r in results]
    adj = holm(pvals) if pvals else []
    for r, p in zip(results, adj):
        r["p_holm"] = float(p)
    out = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "dataset": args.dataset, "index": os.path.abspath(args.index),
           "n_boot": args.n_boot, "boot_seed": args.seed, "equiv_bound": EQUIV,
           "note": 'recompute per seed within replicate and then average; interval is uncorrected 95%; p is two-sided (bootstrap sign); Holm correction listed in p_holm',
           "comparisons": results}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print('After Holm correction:')
    for r in results:
        print('  %-4s vs %-4s p=%.4f → p_holm=%.4f(%s)' % (r["a"], r["b"], r["p_two_sided"],
                                                            r["p_holm"], r["verdict"]))
    print('Write out %s' % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
