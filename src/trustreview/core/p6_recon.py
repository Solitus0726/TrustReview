# P6 侦察：验证 T6.2（file_source 并查集）与 T6.5（796 篇配对论文）的前提是否成立，
# 并把 T6.1 的 5 折方案先算出来看规模。**只读，不改任何产物。**
# 用法（服务器，工作目录 ~/trustreview/proj）：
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
    # 从 file_source 解析出"参与拼接的论文"。
    # 两种命名并存：ICLR/ACL 是数字 stem（104.json <-> ICLR2017_104），
    # NIPS 是 MD5 哈希 stem（01386bd6....json <-> NIPS2013_01386bd6...）——**不能只匹配数字**。
    # 优先按本行论文的 venue 组 id；否则找全局唯一后缀；多个或零个候选一律记 unresolved（不猜）。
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

    print("=== 1) 主口径划分下的论文数 ===")
    cnt = Counter()
    for p, ss in paper_side.items():
        cnt[tuple(sorted(ss))] += 1
    for k, v in cnt.most_common():
        print("   侧别 %-22s 论文 %d" % (str(k), v))
    out["main_split_paper_counts"] = {"|".join(k): v for k, v in cnt.items()}
    n_train = sum(v for k, v in cnt.items() if k == ("train",))
    n_val = sum(v for k, v in cnt.items() if k == ("val",))
    n_test = sum(v for k, v in cnt.items() if k == ("test",))
    print("   train %d / val %d / test %d（应等于 2027 / 434 / 435）" % (n_train, n_val, n_test))
    out["main_split"] = {"train": n_train, "val": n_val, "test": n_test}

    print()
    print("=== 2) T6.2：file_source 解析与论文归属 ===")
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
    print("   concatenate 行 %d；两侧都解析出来 %d（%.1f%%）；file_source 无 stem %d；"
          "只解析出一侧/本行不在其中 %d；单侧 stem 解析失败 %d 次"
          % (n_concat, ok, 100.0 * ok / max(1, n_concat), bad_missing, n_one, bad_unresolved))
    for e in examples:
        print("     行 %-6d %-40s %s -> %s" % (e["row"], e["own"][:40], e["file_source"][:44], e["resolved"]))
    # 并查集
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
    print("   并查集：得 %d 组；最大组 %d 篇；>1 篇的组 %d 个；被绑进多论文组的论文 %d 篇（占 %.1f%%）"
          % (len(groups), sizes[0], sum(1 for s in sizes if s > 1), sum(s for s in sizes if s > 1),
             100.0 * sum(s for s in sizes if s > 1) / len(papers)))
    out["t62"] = {"n_concat_rows": n_concat, "parsed_ok": ok, "missing_ids": bad_missing,
                  "unresolved": bad_unresolved, "n_groups": len(groups),
                  "largest_group": sizes[0], "n_groups_gt1": sum(1 for s in sizes if s > 1),
                  "n_papers_bound": sum(s for s in sizes if s > 1), "examples": examples}

    print()
    print("=== 3) T6.5：配对论文（同篇同时含 LLM 真与 LLM 假）===")
    per_paper = defaultdict(lambda: {"llm_r": 0, "llm_f": 0})
    for i in range(len(df)):
        if src[i] == "LLM":
            per_paper[pap[i]]["llm_f" if lab[i] == 1 else "llm_r"] += 1
    paired = sorted(p for p, v in per_paper.items() if v["llm_r"] > 0 and v["llm_f"] > 0)
    print("   配对论文 %d 篇（方案 §5.7 写 796 篇，需一致）" % len(paired))
    dist = Counter()
    for p in paired:
        dist["|".join(sorted(paper_side[p]))] += 1
    print("   这些论文在主口径里的侧别：%s" % dict(dist))
    n_rows_pair = sum(1 for i in range(len(df)) if pap[i] in set(paired))
    print("   配对论文覆盖的行数 %d（其中 LLM 行 %d）"
          % (n_rows_pair, sum(1 for i in range(len(df)) if pap[i] in set(paired) and src[i] == "LLM")))
    out["t65"] = {"n_paired_papers": len(paired), "main_side_dist": dict(dist),
                  "n_rows": n_rows_pair,
                  "n_llm_rows": sum(1 for i in range(len(df)) if pap[i] in set(paired) and src[i] == "LLM")}

    print()
    print("=== 4) T6.1：5 折规模预估 ===")
    allp = sorted(papers)
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(allp))
    folds = np.array_split(perm, 5)
    sizes_p = [len(f) for f in folds]
    sizes_r = [int(sum(1 for i in range(len(df)) if pap[i] in {allp[j] for j in f})) for f in folds]
    print("   每折论文数 %s（合计 %d）" % (sizes_p, sum(sizes_p)))
    print("   每折行数   %s（合计 %d）" % (sizes_r, sum(sizes_r)))
    lab_bal = []
    for f in folds:
        ps = {allp[j] for j in f}
        m = np.array([pap[i] in ps for i in range(len(df))])
        lab_bal.append(round(float(lab[m].mean()), 4))
    print("   每折假率   %s" % lab_bal)
    out["t61"] = {"fold_paper_sizes": sizes_p, "fold_row_sizes": sizes_r, "fold_fake_rate": lab_bal}

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print()
        print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
