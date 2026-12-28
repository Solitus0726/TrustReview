# Second number for T6.2: source text overlap rate on the train/test side (user decision 2026-09-23: report both the structural leakage surface and the measured text overlap).
# Motivation: cross-side source pairing is a structural leakage surface (the source paper of a fake concatenation falls on the training side); but whether it becomes textual leakage,
# Needs measurement: T5.4 already found that cross-paper concatenation in the corpus is not verbatim copying; this measures the same thing on the specific "cross-side pairing" set.
# Protocol: for each cross-side source pair (training-side paper X, test-side paper Y), compute the maximum n-gram overlap between the review texts of X and Y;
# The baseline randomly samples the same number of "cross-side but non-source-paired" paper pairs. Report both together so the overlap rate is meaningful.
# Usage (server, working dir ~/trustreview/proj):
#   python t62_overlap.py --out ~/trustreview/results/t62_overlap.json

import argparse
import json
import os
import re
from collections import defaultdict
from datetime import datetime

import dgl
import numpy as np
import pandas as pd

STEM = re.compile(r"([^\s+]+?)\.json")
TOK = re.compile(r"[a-z0-9]+")


def toks(t):
    return TOK.findall(str(t).lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--sides", default=os.path.expanduser("~/trustreview/results/p6_sides"))
    ap.add_argument("--n", type=int, default=20, help='n-gram length (aligned with the 20-gram convention of T5.4)')
    ap.add_argument("--n_random", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    pap = df.Paper_id.to_numpy()
    papers = sorted(set(pap))
    by_stem = defaultdict(list)
    for p in papers:
        by_stem[p.rsplit("_", 1)[-1]].append(p)

    def resolve(own, fs):
        venue = own.rsplit("_", 1)[0]
        out = []
        for st in STEM.findall(str(fs)):
            c = "%s_%s" % (venue, st)
            if c in set(papers):
                out.append(c)
            elif len(by_stem.get(st, [])) == 1:
                out.append(by_stem[st][0])
        return out

    pairs = set()
    for _, r in df[df.source == "concatenate"].iterrows():
        res = resolve(r["Paper_id"], r["file_source"])
        for a in res:
            for b in res:
                if a != b:
                    pairs.add(tuple(sorted((a, b))))
    print('Source pairs: %d' % len(pairs))

    rows_of = defaultdict(list)
    for i, p in enumerate(pap):
        rows_of[p].append(i)
    grams = {}
    for p in papers:
        s = set()
        for i in rows_of[p]:
            w = toks(df.review.iat[i])
            for j in range(len(w) - args.n + 1):
                s.add(tuple(w[j:j + args.n]))
        grams[p] = s

    def max_overlap(x, y):
        gx, gy = grams[x], grams[y]
        if not gx or not gy:
            return 0.0, 0
        inter = len(gx & gy)
        return inter / float(min(len(gx), len(gy))), inter

    with open(os.path.join(args.sides, "main.json"), encoding="utf-8") as fh:
        side = json.load(fh)
    with open(os.path.join(args.sides, "t62_source_group.json"), encoding="utf-8") as fh:
        side_sg = json.load(fh)

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "n_gram": args.n,
           "n_source_pairs": len(pairs),
           "note": 'structural leakage surface = number of source pairs crossing train/test; text overlap = the review text on both sides of that pair '
                   'Proportion of the %d-gram intersection relative to the smaller side. Both are meaningful only together.' % args.n}

    for name, sd in (("main", side), ("source_group", side_sg)):
        cross = [(a, b) for (a, b) in pairs if sd[a] != sd[b]]
        ov, any_ov = [], 0
        for a, b in cross:
            r, inter = max_overlap(a, b)
            ov.append(r)
            if inter > 0:
                any_ov += 1
        out[name] = {"n_cross_side_pairs": len(cross),
                     "share_of_pairs_cross_side": round(len(cross) / max(1, len(pairs)), 6),
                     "pairs_with_any_overlap": any_ov,
                     "share_pairs_with_any_overlap": round(any_ov / max(1, len(cross)), 6),
                     "overlap_mean": round(float(np.mean(ov)), 6) if ov else None,
                     "overlap_median": round(float(np.median(ov)), 6) if ov else None,
                     "overlap_p90": round(float(np.percentile(ov, 90)), 6) if ov else None,
                     "overlap_max": round(float(np.max(ov)), 6) if ov else None}
        print('[%s] cross-side pairs %d (%.1f%%) | %d with any %d-gram overlap (%.1f%%) | overlap rate median %.4f mean %.4f max %.4f'
              % (name, len(cross), 100.0 * len(cross) / max(1, len(pairs)), args.n, any_ov,
                 100.0 * any_ov / max(1, len(cross)), np.median(ov) if ov else -1,
                 np.mean(ov) if ov else -1, np.max(ov) if ov else -1))

    # Random baseline: the same number of "cross-side but non-source pairs"
    rng = np.random.RandomState(args.seed)
    tr = [p for p in papers if side[p] == "train"]
    te = [p for p in papers if side[p] == "test"]
    n_rand = min(args.n_random, len(tr) * len(te))
    ov, any_ov = [], 0
    for _ in range(n_rand):
        a, b = tr[rng.randint(len(tr))], te[rng.randint(len(te))]
        if tuple(sorted((a, b))) in pairs:
            continue
        r, inter = max_overlap(a, b)
        ov.append(r)
        if inter > 0:
            any_ov += 1
    out["random_baseline"] = {"n_pairs": len(ov), "pairs_with_any_overlap": any_ov,
                              "share_pairs_with_any_overlap": round(any_ov / max(1, len(ov)), 6),
                              "overlap_mean": round(float(np.mean(ov)), 6),
                              "overlap_median": round(float(np.median(ov)), 6),
                              "overlap_p90": round(float(np.percentile(ov, 90)), 6)}
    print('[random baseline] n=%d | %.1f%% with any overlap | overlap rate median %.4f mean %.4f'
          % (len(ov), 100.0 * any_ov / max(1, len(ov)), np.median(ov), np.mean(ov)))
    print()
    print('Reading: if the text overlap rate of source pairs is **of the same order of magnitude** as the random baseline, it shows that the structural leakage surface has not turned into verbatim text leakage—'
          'This is consistent with the finding of T5.4 (concatenation is not verbatim copying).')
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
