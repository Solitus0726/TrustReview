# T6.2 的第二个数：训练/测试侧的**来源文本重叠率**（用户 2026-09-23 定：结构性泄漏面与实测文本重叠两个都报）。
# 动机：来源配对跨侧是**结构性**泄漏面（拼假的来源论文落在训练侧）；但它到底会不会变成**文本**泄漏，
# 要实测——T5.4 已经发现语料里的跨论文拼接并非逐字搬运，这里把同一件事放到"跨侧配对"这个具体集合上量一遍。
# 口径：对每个跨侧来源配对 (训练侧论文 X, 测试侧论文 Y)，算 X 与 Y 的评审文本之间的最大 n-gram 重叠；
#       基线是随机抽同样多的"跨侧但非来源配对"的论文对。两者一起报，重叠率才有意义。
# 用法（服务器，工作目录 ~/trustreview/proj）：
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
    ap.add_argument("--n", type=int, default=20, help="n-gram 长度（与 T5.4 的 20-gram 口径对齐）")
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
    print("来源配对 %d 个" % len(pairs))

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
           "note": "结构性泄漏面 = 来源配对跨 train/test 的个数；文本重叠 = 该配对两侧评审文本的 "
                   "%d-gram 交集占较小一侧的比例。两者一起才有意义。" % args.n}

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
        print("[%s] 跨侧配对 %d（占 %.1f%%）| 有任何 %d-gram 重叠的 %d 个（%.1f%%）| 重叠率 中位 %.4f 均值 %.4f 最大 %.4f"
              % (name, len(cross), 100.0 * len(cross) / max(1, len(pairs)), args.n, any_ov,
                 100.0 * any_ov / max(1, len(cross)), np.median(ov) if ov else -1,
                 np.mean(ov) if ov else -1, np.max(ov) if ov else -1))

    # 随机基线：同样数量的"跨侧但非来源配对"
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
    print("[随机基线] n=%d | 有任何重叠的 %.1f%% | 重叠率 中位 %.4f 均值 %.4f"
          % (len(ov), 100.0 * any_ov / max(1, len(ov)), np.median(ov), np.mean(ov)))
    print()
    print("读法：若来源配对的文本重叠率与随机基线**同量级**，说明结构性泄漏面没有变成逐字文本泄漏——"
          "这与 T5.4 的发现（拼接不是逐字搬运）一致。")
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
