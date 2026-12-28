# P3 completeness reconciliation: per-item configuration in the plan vs the actual run summary table; also compute actual GPU hours
# Read only the run summary table, no training. Usage (local):
#   python p3_audit.py --index "../results/p3_run_index_full.tsv"

import argparse
import csv
import os
from collections import defaultdict

# Configuration → expected seed count required by scheme §5.2 / T3.5. Keys are the (dataset, arm) or (dataset, cols) features in index
EXPECT = [
    # (task, description, expected config count, seeds per config, matching method, matching value)
    ('T3.1 group A', "A2 gap", 3, ("cols", "gap")),
    ('T3.1 group A', "A3 halfsim", 3, ("cols", "halfsim")),
    ('T3.1 group A', "A5 z+gap", 3, ("cols", "z,gap")),
    ('T3.1 group A', "A6 z+halfsim", 3, ("cols", "z,halfsim")),
    ('T3.1 group A', 'A7 the two sets of cut points do not include z', 3, ("cols", "gap_q1,halfsim_q1,gap_q3,halfsim_q3")),
    ('T3.1 group B', 'M4 as edge weight', 3, ("arm", "M0|ew=w_M4.npz")),
    ('T3.1 group B', 'Both paths enabled', 3, ("arm", "M4|ew=w_M4.npz")),
    ('T3.1 group E', "z+oddgap", 3, ("cols", "z,oddgap")),
    ('T3.1 group E', "z+gap+halfsim+spread", 3, ("cols", "z,gap,halfsim,spread")),
    ('T3.1 group E', 'Three sets of cut points', 3, ("cols", "z,gap,halfsim,gap_q1,halfsim_q1,gap_q3,halfsim_q3")),
    ('T3.1 group E', 'Sentence granularity', 3, ("ds_cols", "all_2type_paper|feat_all_sent.npz|z,gap,halfsim")),
    ('T3.1 group E', "gap_med", 3, ("cols", "z,gap_med,halfsim_med")),
    ('T3.1 group E', "gap_min", 3, ("cols", "z,gap_min,halfsim_min")),
    ('T3.2 group C', 'Three-type graphs + residual', 5, ("arm", "M0|3t")),
    ('T3.2 group C', 'Three-type graphs + no residual', 5, ("arm", "M0|3t|nores")),
    ('T3.2 group C', 'Two-type graph + no residual', 5, ("arm", "M0|nores")),
    ('T3.2 group C', 'Isomorphic GCN', 5, ("arm", "M0|GCN")),
    ('T3.2 group C', 'Isomorphic GAT', 5, ("arm", "M0|GAT")),
    ('T3.2 group C', 'T0 no graph no features', 5, ("arm", "M0|MLP")),
    ('T3.2 group C', 'T1-z no graph + z', 5, ("arm", "M4|MLP")),
    ('T3.4 group D', "w/o e_writes", 3, ("arm", "M0|3t|no_ewrite")),
    ('T3.4 group D', "w/o e_about", 3, ("arm", "M0|3t|no_eabout")),
    ('T3.4 group D', "w/o e_review", 3, ("arm", "M0|3t|no_ereview")),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=os.path.join("..", "results", "p3_run_index_full.tsv"))
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(args.index, encoding="utf-8"), delimiter="\t")
            if (r.get("status") or "") == "done"]
    print("""Completed runs total: %d
""" % len(rows))

    def match(kind, val):
        out = []
        for r in rows:
            if kind == "cols":
                if (r.get("cols") or "") == val and r["dataset"] == "all_2type_paper":
                    out.append(r)
            elif kind == "arm":
                if r["arm"] == val:
                    out.append(r)
            elif kind == "ds_cols":
                ds, feat, cols = val.split("|")
                if r["dataset"] == ds and os.path.basename(r.get("feat") or "") == feat and (r.get("cols") or "") == cols:
                    out.append(r)
        return out

    print("%-10s %-26s %6s %6s %8s" % ('Task', 'Config', 'Expected', 'actual', 'GPU hours'))
    print("-" * 62)
    total_h = 0.0
    total_n = 0
    seen = set()
    bad = []
    for task, label, want, (kind, val) in EXPECT:
        got = match(kind, val)
        h = sum(float(r.get("wall_s") or 0) for r in got) / 3600.0
        total_h += h
        total_n += len(got)
        for r in got:
            seen.add(r["dir"])
        flag = "" if len(got) == want else '  <<< mismatch'
        if flag:
            bad.append((task, label, want, len(got)))
        print("%-10s %-26s %6d %6d %8.1f%s" % (task, label, want, len(got), h, flag))
    print("-" * 62)
    print('The above configuration totals %d runs, %.1f GPU hours' % (total_n, total_h))

    # Runs not in the list above (including T3.5 hyperparameters/encoder/split, group F, matched column T1-raw, etc.)
    rest = [r for r in rows if r["dir"] not in seen]
    by_ds = defaultdict(lambda: [0, 0.0])
    for r in rest:
        by_ds[r["dataset"]][0] += 1
        by_ds[r["dataset"]][1] += float(r.get("wall_s") or 0) / 3600.0
    print("""
Other runs (by dataset):""")
    rh = 0.0
    for ds, (n, h) in sorted(by_ds.items(), key=lambda x: -x[1][1]):
        print('  %-24s %4d items  %7.1f GPU hours' % (ds, n, h))
        rh += h
    print('  remaining total %d, %.1f GPU hours' % (len(rest), rh))
    print("""
All P3-related: %d runs, %.1f GPU hours""" % (len(rows), total_h + rh))
    print('Plan P3 budget: 116 GPU hours (14 ablation + 46 group C + 1 group F + 34 group D + 21 hyperparameter)')
    if bad:
        print("""
!! Configurations with mismatched counts:""")
        for t, lab, w, g in bad:
            print('   %s %s: expected %d, actual %d' % (t, lab, w, g))
    else:
        print("""
The number of configurations in all listed items matches the plan.""")

    # Measured wall-clock time of the three-type graph runs (the plan assumes 3.8 hours/run)
    print("""
Measured wall-clock time of the three figure-type runs (the plan assumes 3.8 hours/run):""")
    tri = [r for r in rows if r["dataset"] == "all_3type_paper"]
    if tri:
        hs = sorted(float(r.get("wall_s") or 0) / 3600.0 for r in tri)
        print('  total %d; median %.2f hours; min %.2f; max %.2f; sum %.1f hours'
              % (len(tri), hs[len(hs) // 2], hs[0], hs[-1], sum(hs)))
        for r in tri:
            print('     %-46s %6.0f epochs  %.2f hours  AUROC %s'
                  % (r["arm"], float(r.get("epochs") or 0), float(r.get("wall_s") or 0) / 3600.0, r.get("auroc")))


if __name__ == "__main__":
    main()
