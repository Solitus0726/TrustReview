# P6's four side-assignment generators (for `build_merged_graph.py --side_json`).
# Mode:
# main reproduces the main split (used for the neutral check of --side_json: given the same side, it should build a graph item-by-item identical to the main graph)
# kfold T6.1 grouped 5-fold: each fold test 20% / val 10% / train 70% (decided by user 2026-09-23)
# source_group T6.2 union-find by file_source: bind the spliced row and its two source papers to the same side
# paired_oof T6.5 paired OOF: 5-fold on 796 paired papers, two training-set definitions
#
# Key conventions (sources: measurements in p6_recon.py):
# * Two naming conventions coexist for the file_source stem: ICLR/ACL use numbers (104.json <-> ICLR2017_104),
# NIPS uses an MD5 hash (01386bd6....json <-> NIPS2013_01386bd6...); parsing must use the stem, not digits;
# * Pairing is strictly pairwise (largest union-find group is 2 papers), one entry per direction, 1415 pairs + 66 singletons in total;
# * The 796 paired papers split in the main protocol as train 561 / val 124 / test 111.
# Usage (server, working dir ~/trustreview/proj):
#   python make_folds.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --main_meta data/all_2type_paper/meta.json --out_dir ~/trustreview/results/p6_sides

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

STEM = re.compile(r"([^\s+]+?)\.json")


def load_csv(path):
    df = pd.read_csv(path)
    df["Paper_id"] = df.Paper_id.astype(str)
    return df


def source_pairs(df):
    # Union-find: bind each concatenated row to the two papers it references. Returns (pairs, stats)
    papers = set(df.Paper_id)
    by_stem = defaultdict(list)
    for p in papers:
        by_stem[p.rsplit("_", 1)[-1]].append(p)
    edges, unresolved = set(), 0
    for _, r in df[df.source == "concatenate"].iterrows():
        own = r["Paper_id"]
        venue = own.rsplit("_", 1)[0]
        res = []
        for st in STEM.findall(str(r["file_source"])):
            cand = "%s_%s" % (venue, st)
            if cand in papers:
                res.append(cand)
            else:
                hits = by_stem.get(st, [])
                if len(hits) == 1:
                    res.append(hits[0])
                else:
                    unresolved += 1
        for a in res:
            for b in res:
                if a != b:
                    edges.add(tuple(sorted((a, b))))
    parent = {p: p for p in papers}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups = defaultdict(list)
    for p in papers:
        groups[find(p)].append(p)
    return sorted([sorted(v) for v in groups.values()]), {"n_edges": len(edges), "unresolved": unresolved}


def assign_groups(groups, ratios, seed):
    # Assign whole groups (not papers) to keep a group from spanning sides; use a greedy method to bring each side's paper count close to the target ratio
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(groups))
    total = sum(len(g) for g in groups)
    target = {"train": ratios[0] * total, "val": ratios[1] * total, "test": ratios[2] * total}
    cur = {"train": 0, "val": 0, "test": 0}
    side_of = {}
    for i in order:
        g = groups[i]
        # Assign to the side with the "largest current gap"
        best = max(target, key=lambda k: target[k] - cur[k])
        cur[best] += len(g)
        for p in g:
            side_of[p] = best
    return side_of


def emit(path, side_of, papers, extra=None):
    missing = [p for p in papers if p not in side_of]
    if missing:
        raise SystemExit('Side not covered for %d papers, e.g. %s' % (len(missing), missing[:3]))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({p: side_of[p] for p in papers}, fh, ensure_ascii=False, indent=0, sort_keys=True)
        fh.write("\n")
    c = Counter(side_of[p] for p in papers)
    return {"path": os.path.abspath(path), "n_papers": len(papers), "counts": dict(c), "extra": extra}


def stat(df, side_of, label):
    lab = df["label"].to_numpy().astype(int)
    pap = df.Paper_id.to_numpy()
    out = {}
    for s in ("train", "val", "test", "unused"):
        m = np.array([side_of.get(p) == s for p in pap])
        if m.sum() == 0 and s == "unused":
            continue
        out[s] = {"papers": len({p for p in pap[m]}), "rows": int(m.sum()),
                  "fake_rate": round(float(lab[m].mean()), 6) if m.sum() else None}
    return {"label": label, "sides": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--main_meta", default="data/all_2type_paper/meta.json")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    df = load_csv(args.csv)
    papers = sorted(set(df.Paper_id))
    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {"created_at": datetime.now().isoformat(timespec="seconds"), "seed": args.seed,
                "n_papers": len(papers), "n_rows": int(len(df)), "files": []}

    # ---- main: replicate the main protocol for the neutral check ----
    with open(args.main_meta, encoding="utf-8") as fh:
        mm = json.load(fh)["split_manifest"]
    side_main = {}
    for p in mm["train_papers"]:
        side_main[p] = "train"
    for p in mm["val_papers"]:
        side_main[p] = "val"
    for p in mm["test_papers"]:
        side_main[p] = "test"
    f = os.path.join(args.out_dir, "main.json")
    manifest["files"].append(emit(f, side_main, papers, {"purpose": 'Neutral check: should match the main figure item by item'}))
    manifest["main_stat"] = stat(df, side_main, "main")

    # ---- T6.1: grouped 5-fold ----
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(papers))
    folds = [sorted(np.array(papers)[f].tolist()) for f in np.array_split(perm, args.folds)]
    for k in range(args.folds):
        test_p = set(folds[k])
        rest = [p for p in papers if p not in test_p]
        # Split the remaining 80% again at 87.5/12.5 -> train 70% / val 10%
        rr = np.random.RandomState(args.seed + 100 + k)
        rest_arr = np.array(rest)[rr.permutation(len(rest))]
        n_val = int(round(len(rest_arr) * 0.125))
        val_p = set(rest_arr[:n_val].tolist())
        side = {}
        for p in papers:
            side[p] = "test" if p in test_p else ("val" if p in val_p else "train")
        fp = os.path.join(args.out_dir, "t61_fold%d.json" % k)
        manifest["files"].append(emit(fp, side, papers, {"purpose": 'T6.1 Fold %d' % k}))
        manifest.setdefault("t61", []).append(stat(df, side, "fold%d" % k))

    # ---- T6.2: source grouping ----
    groups, ginfo = source_pairs(df)
    side_sg = assign_groups(groups, (0.70, 0.15, 0.15), args.seed)
    fp = os.path.join(args.out_dir, "t62_source_group.json")
    gside = Counter()
    for g in groups:
        gside[side_sg[g[0]]] += 1
    manifest["files"].append(emit(fp, side_sg, papers,
                                  {"purpose": 'T6.2 Source grouping (union-find %d groups: %d pairs + %d single papers)'
                                              % (len(groups), sum(1 for g in groups if len(g) > 1),
                                                 sum(1 for g in groups if len(g) == 1)),
                                   "groups_per_side": dict(gside), "n_edges": ginfo["n_edges"],
                                   "unresolved_stems": ginfo["unresolved"]}))
    manifest["t62_stat"] = stat(df, side_sg, "source_group")
    # Leakage surface of "source pairing crosses sides" under the main rule (the first number T6.2 must report)
    cross_main = sum(1 for g in groups if len(g) > 1 and len({side_main[p] for p in g}) > 1)
    cross_sg = sum(1 for g in groups if len(g) > 1 and len({side_sg[p] for p in g}) > 1)
    manifest["t62_leakage"] = {"n_pairs": sum(1 for g in groups if len(g) > 1),
                               "cross_side_pairs_main": cross_main,
                               "cross_side_pairs_source_group": cross_sg,
                               "note": 'Source pairs across sides = a spliced fake source paper falls on the other side, which is a structural leakage surface'}

    # ---- T6.5: paired OOF ----
    lab = df["label"].to_numpy().astype(int)
    src = df["source"].astype(str).to_numpy()
    pap = df.Paper_id.to_numpy()
    llm = defaultdict(lambda: {"r": 0, "f": 0})
    for i in range(len(df)):
        if src[i] == "LLM":
            llm[pap[i]]["f" if lab[i] == 1 else "r"] += 1
    paired = sorted(p for p, v in llm.items() if v["r"] > 0 and v["f"] > 0)
    main_train = set(mm["train_papers"])
    main_val = set(mm["val_papers"])
    paired_val_pool = [p for p in paired if p in main_val]
    pp = np.array(paired)[np.random.RandomState(args.seed).permutation(len(paired))]
    pfolds = [sorted(x.tolist()) for x in np.array_split(pp, args.folds)]
    for k in range(args.folds):
        test_p = set(pfolds[k])
        val_p = {p for p in paired_val_pool if p not in test_p}
        rest_paired = {p for p in paired if p not in test_p and p not in val_p}
        for ver, train_extra in ((1, 'Main-protocol training set + remaining paired papers'),
                                 (2, 'Train only on paired papers')):
            base = main_train if ver == 1 else set()
            side = {}
            for p in papers:
                if p in test_p:
                    side[p] = "test"
                elif p in val_p:
                    side[p] = "val"
                elif p in rest_paired or p in base:
                    side[p] = "train"
                else:
                    side[p] = "unused"
            fp = os.path.join(args.out_dir, "t65_v%d_fold%d.json" % (ver, k))
            manifest["files"].append(emit(fp, side, papers,
                                          {"purpose": 'T6.5 Fold %d v%d (train = %s)' % (k, ver, train_extra)}))
            manifest.setdefault("t65_v%d" % ver, []).append(stat(df, side, "v%d_fold%d" % (ver, k)))
    manifest["t65_info"] = {"n_paired_papers": len(paired),
                            "paired_in_main": {"train": sum(1 for p in paired if p in main_train),
                                               "val": len(paired_val_pool),
                                               "test": sum(1 for p in paired if p in set(mm["test_papers"]))},
                            "fold_paper_sizes": [len(f) for f in pfolds]}

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print('Side files written to %s (%d in total)' % (args.out_dir, len(manifest["files"])))
    print("[main]      %s" % manifest["main_stat"]["sides"])
    print('[T6.1]      papers per fold %s; rows per fold %s'
          % ([x["sides"]["test"]["papers"] for x in manifest["t61"]],
             [x["sides"]["test"]["rows"] for x in manifest["t61"]]))
    print('[T6.2]      union-find %d groups; main-definition cross-side pairs %d -> after source grouping %d'
          % (len(groups), cross_main, cross_sg))
    print('[T6.5]      paired papers %d (main definition %s); per-fold test %s papers'
          % (len(paired), manifest["t65_info"]["paired_in_main"], [len(f) for f in pfolds]))
    print('Write out %s' % os.path.join(args.out_dir, "manifest.json"))


if __name__ == "__main__":
    main()
