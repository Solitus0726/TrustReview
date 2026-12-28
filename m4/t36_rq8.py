# T3.6：RQ8 的三格判读（T1-raw / T1-z / M4）与同构、无图对照的统计。
# 口径与 p2_stats.py 完全一致（同一个 cluster bootstrap：按论文重采样 1,000 次，
# **每个 replicate 内逐 seed 重算 AUROC 再平均**，不允许先算标量再平均），复用它的函数避免两套实现漂移。
# RQ8 是探索性（方案 §6.2：只报区间与效应量，不套用确认性的"优越/等价"判据），所以这里只出：
#   点估计差值、95% 区间、逐 seed 同号个数、以及区间相对 ±0.01 等效界的位置。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python t36_rq8.py --index ~/trustreview/results/p3_run_index_full.tsv \
#       --out ~/trustreview/results/t36_rq8.json --n_boot 1000

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
from sklearn.metrics import roc_auc_score

from p2_stats import load_test_pred, paper_of_review

# 臂名直接取自 index_runs.py 生成的标签（避免手抄出错）
T1_RAW = "C:feat_all.npz|s_raw,gap_raw,halfsim_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw|MLP"
T1_Z = "M4|MLP"
T0 = "M0|MLP"
F_LEARN = "C:feat_all.npz|s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw"
# 列数对齐的 T1-raw（5 列原始量 + MLP，与 M4 的 5 列一一对应；2026-09-22 按用户定夺补跑）
T1_RAW5 = "C:feat_all.npz|s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw|MLP"

# (A, B, 这条对比回答什么)
COMPARISONS = [
    ("M4", T1_Z, "参照系已进特征时，图还值多少（RQ8 可检验的那一半）"),
    (T1_Z, T0, "有论文内参照系、无图：值多少"),
    (T1_RAW, T0, "只有原始量（7 列）、无参照系、无图：值多少"),
    (T1_RAW5, T0, "只有原始量（5 列，与 M4 列数对齐）、无图：值多少"),
    (T1_Z, T1_RAW, "参照系本身（无图，7 列原始量）带来的差"),
    (T1_Z, T1_RAW5, "参照系本身（无图，**列数对齐**）带来的差"),
    (T1_RAW, T1_RAW5, "旧 T1-raw 多带的 2 列（gap_raw/halfsim_raw）值多少"),
    ("M4", T1_RAW5, "图 + 参照系 对 无图 + 原始量（列数对齐）"),
    ("M0", T0, "无特征时，图本身带来的差"),
    ("M0|GCN", T0, "同构 GCN 对 无图无特征"),
    ("M0|GAT", T0, "同构 GAT 对 无图无特征"),
    ("M0", "M0|GCN", "异质结构对同构 GCN"),
    ("M0", "M0|GAT", "异质结构对同构 GAT"),
    (F_LEARN, "M4", "可学习参照系 对 固定论文内 z（F 组）"),
    (F_LEARN, T1_RAW5, "可学习参照系 + 图 对 原始量 + 无图（列数对齐）"),
]
EQUIV = 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = defaultdict(dict)
    with open(args.index, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r.get("dataset") or "") != args.dataset or (r.get("status") or "") != "done":
                continue
            runs[r["arm"]][int(r["seed"])] = r["dir"]
    print("载入 %d 个臂" % len(runs))

    cache = {}

    def preds(arm, seed):
        key = (arm, seed)
        if key not in cache:
            cache[key] = load_test_pred(runs[arm][seed])
        return cache[key]

    por = paper_of_review(args.dataset)
    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "n_boot": args.n_boot, "equiv_bound": EQUIV, "note": "RQ8 探索性：只报区间与效应量",
           "arms": {a: {"n_seed": len(v), "seeds": sorted(v), "dirs": {str(k): v[k] for k in sorted(v)}}
                    for a, v in runs.items() if a in {c[0] for c in COMPARISONS} | {c[1] for c in COMPARISONS}},
           "comparisons": []}

    for a_arm, b_arm, question in COMPARISONS:
        if a_arm not in runs or b_arm not in runs:
            print("[跳过] %s vs %s：索引里没有该臂" % (a_arm, b_arm))
            out["comparisons"].append({"a": a_arm, "b": b_arm, "question": question, "status": "缺臂"})
            continue
        seeds = sorted(set(runs[a_arm]) & set(runs[b_arm]))
        if len(seeds) < 3:
            print("[跳过] %s vs %s：共同 seed 只有 %d 个" % (a_arm, b_arm, len(seeds)))
            out["comparisons"].append({"a": a_arm, "b": b_arm, "question": question,
                                       "status": "共同 seed 不足", "n_seed": len(seeds)})
            continue
        nid0, _, label0 = preds(a_arm, seeds[0])
        groups = por[nid0]
        uniq = np.unique(groups)
        idx_by_group = {g: np.where(groups == g)[0] for g in uniq}

        full_a, full_b, per_seed = [], [], []
        for s in seeds:
            nid_a, p_a, y_a = preds(a_arm, s)
            nid_b, p_b, y_b = preds(b_arm, s)
            if not (np.array_equal(nid_a, nid_b) and np.array_equal(y_a, y_b)):
                raise SystemExit("%s/%s seed %d 的测试集不一致" % (a_arm, b_arm, s))
            auc_a, auc_b = roc_auc_score(y_a, p_a), roc_auc_score(y_b, p_b)
            full_a.append(auc_a)
            full_b.append(auc_b)
            per_seed.append([int(s), round(float(auc_a), 6), round(float(auc_b), 6),
                             round(float(auc_a - auc_b), 6)])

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
        diff_full = float(np.mean(full_a) - np.mean(full_b))
        n_pos = int((diffs > 0).sum())
        n_neg = int((diffs < 0).sum())
        p_two = 2.0 * min(n_pos, n_neg) / max(1, len(diffs))
        # 与 ±0.01 等效界的相对位置（探索性判读用）
        if lo > EQUIV:
            verdict = "差值为正且区间整体超出 +0.01"
        elif hi < -EQUIV:
            verdict = "差值为负且区间整体超出 -0.01"
        elif lo >= -EQUIV and hi <= EQUIV:
            verdict = "区间完全落在 ±0.01 等效界内"
        else:
            verdict = "区间跨越等效界，方向不明确"
        signs = [x[3] for x in per_seed]
        same = sum(1 for x in signs if x > 0) if diff_full > 0 else sum(1 for x in signs if x < 0)
        rec = {"a": a_arm, "b": b_arm, "question": question, "status": "ok",
               "n_seed": len(seeds), "seeds": seeds,
               "auc_a": round(float(np.mean(full_a)), 6), "auc_b": round(float(np.mean(full_b)), 6),
               "auc_a_sd": round(float(np.std(full_a, ddof=1)), 6) if len(full_a) > 1 else None,
               "auc_b_sd": round(float(np.std(full_b, ddof=1)), 6) if len(full_b) > 1 else None,
               "diff": round(diff_full, 6), "ci95": [round(lo, 6), round(hi, 6)],
               "p_two_sided": round(p_two, 4), "n_boot_used": int(len(diffs)),
               "sign_consistency": "%d/%d" % (same, len(signs)),
               "per_seed": per_seed, "verdict_vs_equiv": verdict}
        out["comparisons"].append(rec)
        print("%-14s - %-10s diff=%+.4f [%+.4f, %+.4f] 同号 %d/%d  %s"
              % (a_arm.split("|")[0][:14], b_arm.split("|")[0][:10], diff_full, lo, hi, same, len(signs), verdict))

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
