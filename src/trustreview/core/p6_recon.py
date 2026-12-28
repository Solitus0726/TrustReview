# P6 reconnaissance: verify whether the premises of T6.2 (file_source union-find) and T6.5 (796 paired papers) hold,
# Also compute the 5-fold scheme for T6.1 first to check the scale. Read-only, no artifacts are modified.
# Usage (server, working dir ~/trustreview/proj):
#   python p6_recon.py --csv data/rebu_reviews/dataset0416_rebuttal.csv --dataset all_2type_paper

import argparse
import json
import os
import re
from collections import Counter, defaultdict

import dgl
import numpy as np
import pandas as pd

FILE_ID = re.compile(r"([^\s+]+?)\.json")


def resolve_source(own, file_source, papers, by_stem):
    # Parse file_source to get the "papers involved in concatenation".
    # Two naming conventions coexist: ICLR/ACL use numeric stems (104.json <-> ICLR2017_104),
    # NIPS uses an MD5 hash stem (01386bd6....json <-> NIPS2013_01386bd6...) , do not match on digits alone.
    # Prefer the venue group id of this row's paper; otherwise look for a globally unique suffix; multiple or zero candidates are always recorded as unresolved (no guessing).
    venue = own.rsplit("_", 1)[0]
    stems = FILE_ID.findall(str(file_source))
    resolved, unresolved = [], 0
    for st in stems:
        cand = "%s_%s" % (venue, st)
        if cand in papers:
            resolved.append(cand)
            continue
        hits = [p for p in by_stem.get(st, []) if p in papers]
        if len(hits) == 1:
            resolved.append(hits[0])
        else:
            unresolved += 1
    return resolved, unresolved, len(stems)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    src = df["source"].astype(str).to_numpy()
    lab = df["label"].to_numpy().astype(int)
    pap = df.Paper_id.to_numpy()

    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    rid = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    side = np.full(len(rid), "?", dtype=object)
    for nm in ("train", "val", "test"):
        side[g.nodes["review"].data["%s_mask" % nm].numpy().astype(bool)] = nm
    paper_side = {}
    for i, p in enumerate(pap):
        paper_side.setdefault(p, set()).add(side[i])

    out = {"n_rows": int(len(df)), "n_papers": int(df.Paper_id.nunique())}

    print('=== 1) Number of papers under the main-criterion split ===')
    cnt = Counter()
    for p, ss in paper_side.items():
        cnt[tuple(sorted(ss))] += 1
    for k, v in cnt.most_common():
        print('   side %-22s paper %d' % (str(k), v))
    out["main_split_paper_counts"] = {"|".join(k): v for k, v in cnt.items()}
    n_train = sum(v for k, v in cnt.items() if k == ("train",))
    n_val = sum(v for k, v in cnt.items() if k == ("val",))
    n_test = sum(v for k, v in cnt.items() if k == ("test",))
    print('   train %d / val %d / test %d (should equal 2027 / 434 / 435)' % (n_train, n_val, n_test))
    out["main_split"] = {"train": n_train, "val": n_val, "test": n_test}

    print()
    print('=== 2) T6.2: file_source parsing and paper attribution ===')
    papers = set(pap)
    by_stem = defaultdict(list)
    for p in papers:
        by_stem[p.rsplit("_", 1)[-1]].append(p)
    n_concat = int((src == "concatenate").sum())
    ok = bad_missing = bad_unresolved = n_one = 0
    examples = []
    edges = set()
    for i in np.where(src == "concatenate")[0]:
        own = pap[i]
        resolved, unres, n_stem = resolve_source(own, df.file_source.iat[i], papers, by_stem)
        if n_stem == 0:
            bad_missing += 1
            continue
        bad_unresolved += unres
        if own not in resolved or len(resolved) < 2:
            n_one += 1
            continue
        ok += 1
        for r in resolved:
            if r != own:
                edges.add((own, r))
        if len(examples) < 5:
            examples.append({"row": int(i), "own": own, "file_source": str(df.file_source.iat[i]),
                             "resolved": resolved})
    print('   concatenate rows %d; both sides parsed %d (%.1f%%); file_source without stem %d;'
          'Only parsed one side / this row is not among them %d; single-side stem parsing failed %d times'
          % (n_concat, ok, 100.0 * ok / max(1, n_concat), bad_missing, n_one, bad_unresolved))
    for e in examples:
        print('     row %-6d %-40s %s -> %s' % (e["row"], e["own"][:40], e["file_source"][:44], e["resolved"]))
    # Union-find
    parent = {p: p for p in papers}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in edges:
        union(a, b)
    groups = defaultdict(list)
    for p in papers:
        groups[find(p)].append(p)
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    print('   union-find: %d groups; largest group %d papers; groups with >1 paper %d; papers bound into multi-paper groups %d (%.1f%%)'
          % (len(groups), sizes[0], sum(1 for s in sizes if s > 1), sum(s for s in sizes if s > 1),
             100.0 * sum(s for s in sizes if s > 1) / len(papers)))
    out["t62"] = {"n_concat_rows": n_concat, "parsed_ok": ok, "missing_ids": bad_missing,
                  "unresolved": bad_unresolved, "n_groups": len(groups),
                  "largest_group": sizes[0], "n_groups_gt1": sum(1 for s in sizes if s > 1),
                  "n_papers_bound": sum(s for s in sizes if s > 1), "examples": examples}

    print()
    print('=== 3) T6.5: paired papers (same paper contains both LLM real and LLM fake) ===')
    per_paper = defaultdict(lambda: {"llm_r": 0, "llm_f": 0})
    for i in range(len(df)):
        if src[i] == "LLM":
            per_paper[pap[i]]["llm_f" if lab[i] == 1 else "llm_r"] += 1
    paired = sorted(p for p, v in per_paper.items() if v["llm_r"] > 0 and v["llm_f"] > 0)
    print('   paired papers %d (plan §5.7 says 796 papers, must match)' % len(paired))
    dist = Counter()
    for p in paired:
        dist["|".join(sorted(paper_side[p]))] += 1
    print('   side of these papers in the main definition: %s' % dict(dist))
    n_rows_pair = sum(1 for i in range(len(df)) if pap[i] in set(paired))
    print('   rows covered by paired papers %d (of which LLM rows %d)'
          % (n_rows_pair, sum(1 for i in range(len(df)) if pap[i] in set(paired) and src[i] == "LLM")))
    out["t65"] = {"n_paired_papers": len(paired), "main_side_dist": dict(dist),
                  "n_rows": n_rows_pair,
                  "n_llm_rows": sum(1 for i in range(len(df)) if pap[i] in set(paired) and src[i] == "LLM")}

    print()
    print('=== 4) T6.1: 5-fold scale estimate ===')
    allp = sorted(papers)
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(allp))
    folds = np.array_split(perm, 5)
    sizes_p = [len(f) for f in folds]
    sizes_r = [int(sum(1 for i in range(len(df)) if pap[i] in {allp[j] for j in f})) for f in folds]
    print('   per-fold paper count %s (total %d)' % (sizes_p, sum(sizes_p)))
    print('   per-fold row count   %s (total %d)' % (sizes_r, sum(sizes_r)))
    lab_bal = []
    for f in folds:
        ps = {allp[j] for j in f}
        m = np.array([pap[i] in ps for i in range(len(df))])
        lab_bal.append(round(float(lab[m].mean()), 4))
    print('   per-fold false rate   %s' % lab_bal)
    out["t61"] = {"fold_paper_sizes": sizes_p, "fold_row_sizes": sizes_r, "fold_fake_rate": lab_bal}

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print()
        print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
