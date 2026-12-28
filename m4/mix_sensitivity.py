# 混合方式的敏感性实验，回答两件事：
#   A. 数据集里的拼接假到底是"前半来自 A、后半来自 B"的整块拼接，还是交错混编？
#      做法：file_source 里写着两个来源论文（形如 "322.json + 329.json"），把拼接评审切成两半，
#      分别算它跟来源 A、来源 B 摘要的最佳匹配余弦，看是否呈现"前半贴 A、后半贴 B"的整块结构。
#      同一套统计也在"随机取两篇无关论文"上跑一遍作零假设基线。
#   B. 部分伪造的剂量-反应：把一条真评审里 p 比例的 claim 换成另一篇论文评审的 claim，
#      两种换法（整块替换 / 均匀交错替换），p 取 0.1/0.25/0.5，看四个量各自从什么比例开始失效。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python mix_sensitivity.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt --n_pairs 200

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

import edge_weight as EW


def sentences_min(text, n):
    return EW.sentences(text, min_words=n)


def best_cos(vec, ca, sa):
    # a 组向量对 b 组向量的"每行最佳匹配"均值
    A = vec.transform(ca)
    B = vec.transform(sa)
    if A.shape[0] == 0 or B.shape[0] == 0:
        return 0.0
    S = (A @ B.T).toarray()
    return float(S.max(axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--cache_dir", default="data/gate2_cache")
    ap.add_argument("--n_pairs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    full = pd.read_csv(args.csv)
    full["Paper_id"] = full.Paper_id.astype(str)
    ab = {}
    for pid, t, a in full.drop_duplicates("Paper_id")[["Paper_id", "title", "abstract"]].values:
        ab[pid] = str(t) + " " + str(a)
    df = full.copy()
    df["_row_id"] = np.arange(len(df))
    want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
    sub = df[df.Paper_id.isin(want)].reset_index(drop=True)

    # ---------- A. 拼接假的构造方式 ----------
    print("=========== A. 数据集里拼接假是整块拼接还是交错混编 ===========")
    concat = sub[(sub.label == 1) & (sub.source.astype(str) == "concatenate")].copy()
    rows = []
    for _, r in concat.iterrows():
        fs = str(r["file_source"])
        ids = re.findall(r"(\d+)\.json", fs)
        if len(ids) != 2:
            continue
        prefix = r["Paper_id"].split("_")[0]
        pa, pb = "%s_%s" % (prefix, ids[0]), "%s_%s" % (prefix, ids[1])
        if pa not in ab or pb not in ab:
            continue
        claims = sentences_min(str(r["review"]), 5)
        if len(claims) < 6:
            continue
        sa, sb = sentences_min(ab[pa], 3), sentences_min(ab[pb], 3)
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1)
        vec.fit(sa + sb + claims)
        cut = len(claims) // 2
        rows.append({"row": int(r["_row_id"]), "host": r["Paper_id"], "src_a": pa, "src_b": pb,
                     "h1_a": best_cos(vec, claims[:cut], sa), "h1_b": best_cos(vec, claims[:cut], sb),
                     "h2_a": best_cos(vec, claims[cut:], sa), "h2_b": best_cos(vec, claims[cut:], sb)})
    R = pd.DataFrame(rows)
    if len(R):
        R["pos_pattern"] = (R.h1_a > R.h1_b) & (R.h2_b > R.h2_a)          # 前半贴 A、后半贴 B
        R["rev_pattern"] = (R.h1_b > R.h1_a) & (R.h2_a > R.h2_b)          # 反向整块
        R["block_any"] = R.pos_pattern | R.rev_pattern
        R["d1"] = R.h1_a - R.h1_b
        R["d2"] = R.h2_a - R.h2_b
        R["asym"] = R.d1 - R.d2
        print("可用样本 %d 条（file_source 有两个来源且两篇都能在 CSV 里找到摘要）" % len(R))
        print("  前半贴 A 且后半贴 B 的比例：%.3f" % R.pos_pattern.mean())
        print("  反向整块（前半贴 B、后半贴 A）的比例：%.3f" % R.rev_pattern.mean())
        print("  两者合计（整块式拼接）：%.3f" % R.block_any.mean())
        print("  不对称度 |d1 − d2| 中位：%.4f；d1 中位 %.4f，d2 中位 %.4f" % (
            R.asym.abs().median(), R.d1.median(), R.d2.median()))

    # 零假设：随机取两篇无关论文做同样统计
    rng = np.random.RandomState(args.seed)
    pids = [p for p in ab if p in set(sub.Paper_id)]
    zero = []
    for _ in range(min(args.n_pairs, len(R) if len(R) else args.n_pairs)):
        pa, pb = rng.choice(pids, 2, replace=False)
        rev = sub[(sub.label == 0) & (sub.source.astype(str) == "original_review")].sample(
            1, random_state=rng.randint(1 << 30)).iloc[0]
        claims = sentences_min(str(rev["review"]), 5)
        if len(claims) < 6:
            continue
        sa, sb = sentences_min(ab[pa], 3), sentences_min(ab[pb], 3)
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1)
        vec.fit(sa + sb + claims)
        cut = len(claims) // 2
        d1 = best_cos(vec, claims[:cut], sa) - best_cos(vec, claims[:cut], sb)
        d2 = best_cos(vec, claims[cut:], sa) - best_cos(vec, claims[cut:], sb)
        zero.append({"d1": d1, "d2": d2, "asym": d1 - d2})
    Z = pd.DataFrame(zero)
    if len(Z):
        print("  零假设（真评审 + 两篇随机论文，n=%d）：不对称度中位 %.4f" % (len(Z), Z.asym.abs().median()))
        print("  判读：拼接假的不对称度中位（%.4f）若明显高于零假设（%.4f），说明是整块式；" % (
            R.asym.abs().median() if len(R) else float("nan"), Z.asym.abs().median()))
        print("        若两者接近，说明拼接至少不是前半一篇、后半另一篇的简单结构。")

    # ---------- B. 部分伪造的剂量-反应 ----------
    print()
    print("=========== B. 部分伪造的剂量-反应（把 p 比例的 claim 换成别篇论文的）===========")
    seg_list, seg_owner = [], []
    for pid, t, a in sub.drop_duplicates("Paper_id")[["Paper_id", "title", "abstract"]].values:
        for s in sentences_min(str(t) + " " + str(a), 3):
            seg_list.append(s)
            seg_owner.append(pid)
    claims, claim_row = [], []
    for i, txt in enumerate(sub["review"].fillna("").astype(str).values):
        for c in EW.sentences(txt, min_words=5):
            claims.append(c)
            claim_row.append(i)

    # 词法空间：claim 与论文段落一起拟合（敏感性探针用，不涉及训练/评测划分）
    tvec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
    tvec.fit(claims + seg_list)
    Xc = np.asarray(tvec.transform(claims).todense(), dtype=np.float32)
    Xc /= (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)
    Xs_all = np.asarray(tvec.transform(seg_list).todense(), dtype=np.float32)
    Xs_all /= (np.linalg.norm(Xs_all, axis=1, keepdims=True) + 1e-9)
    seg_by_paper = defaultdict(list)
    for j, p in enumerate(seg_owner):
        seg_by_paper[p].append(j)

    real = sub[(sub.label == 0) & (sub.source.astype(str) == "original_review")].copy()
    real["n_claim"] = [len([j for j, r in enumerate(claim_row) if r == i]) for i in real.index]
    pool = real[real.n_claim >= 10]
    print("可用真评审 %d 条（至少 10 条 claim）" % len(pool))
    order = rng.permutation(len(pool))
    half = len(order) // 2
    pairs = [(int(pool.iloc[a].name), int(pool.iloc[b].name)) for a, b in zip(order[:half], order[half:])
             if pool.iloc[a].Paper_id != pool.iloc[b].Paper_id][:args.n_pairs]

    claim_idx = defaultdict(list)
    for j, r in enumerate(claim_row):
        claim_idx[int(r)].append(j)

    def measures(idx_list, host_paper):
        idx = np.array(idx_list)
        V = Xc[idx]
        Sx = Xs_all[seg_by_paper[host_paper]]
        best = (V @ Sx.T).max(axis=1)
        cut = max(1, len(idx) // 2)
        v1, v2 = V[:cut].mean(axis=0), V[cut:].mean(axis=0)
        halfsim = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
        gap = float(best[:cut].mean() - best[cut:].mean())
        odd, even = V[0::2], V[1::2]
        oddgap = float((odd @ Sx.T).max(axis=1).mean() - (even @ Sx.T).max(axis=1).mean())
        M = V @ V.T
        iu = np.triu_indices(len(idx), k=1)
        spread = float(M[iu].mean())
        return {"halfsim": halfsim, "gap": abs(gap), "oddgap": abs(oddgap), "spread": spread}

    recs = []
    for ia, ib in pairs:
        A_idx = claim_idx[ia]
        B_idx = claim_idx[ib]
        host = sub.Paper_id.iat[ia]
        base = measures(A_idx, host)
        n = len(A_idx)
        for p in (0.1, 0.25, 0.5):
            k = max(1, int(round(n * p)))
            ib_take = list(rng.permutation(B_idx)[:k])
            # 整块替换：用别篇的 claim 覆盖尾部一段
            block = A_idx[:n - k] + ib_take
            # 均匀交错替换：在等间隔的位置插进别篇的 claim
            positions = set(np.linspace(0, n - 1, k).astype(int).tolist())
            inter, bi = [], 0
            for i, j in enumerate(A_idx):
                if i in positions and bi < len(ib_take):
                    inter.append(ib_take[bi])
                    bi += 1
                else:
                    inter.append(j)
            for mode, variant in (("block", block), ("interleave", inter)):
                m = measures(variant, host)
                for name in ("halfsim", "gap", "oddgap", "spread"):
                    recs.append({"p": p, "mode": mode, "metric": name,
                                 "base": base[name], "val": m[name]})
    D = pd.DataFrame(recs)
    print()
    print("各比例下，被替换后的值与未替换值的分离度（正类=被替换；>0.5 表示该量对伪造部分有反应）：")
    print("  %-8s %-11s %s" % ("比例", "换法", " ".join("%-9s" % m for m in ("halfsim", "gap", "oddgap", "spread"))))
    for p in (0.1, 0.25, 0.5):
        for mode in ("block", "interleave"):
            cells = []
            for name in ("halfsim", "gap", "oddgap", "spread"):
                s = D[(D.p == p) & (D["mode"] == mode) & (D.metric == name)]
                y = np.r_[np.ones(len(s)), np.zeros(len(s))]
                auc = roc_auc_score(y, np.r_[s.val.values, s.base.values])
                cells.append("%-9.3f" % auc)
            print("  %-8.2f %-11s %s" % (p, mode, " ".join(cells)))
    print()
    print("说明：halfsim/spread 的数值越大越同质，所以若被替换后变小，AUC 会低于 0.5（方向正确）；")
    print("      gap/oddgap 取绝对值后越大表示两半（或奇偶句）差异越大，AUC 高于 0.5 表示方向正确。")


if __name__ == "__main__":
    main()
