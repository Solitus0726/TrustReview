# 档 1 显式特征：算全部特征列并导出 npz，供图上注入（--edge_feature_cols 选列）。
# 口径与 edge_weight.py 完全一致：论文侧 title+abstract、claim=评审分句 min_words=5（句子粒度版传 1）、
# TF-IDF(stop_words=english, sublinear_tf=True, min_df=2) 只在训练侧拟合、论文级划分 seed 0。
#
# 列（主案与消融用；raw 后缀的列不做论文内标准化，供 C 组 T1-raw 臂）：
#   z         词法一致性分 s 的论文内 z（直接沿用 lex_npz 的 z，保证与词法档逐位一致）
#   s_raw     词法一致性原始分 s（未标准化）
#   gap       前一半与后一半"各自与论文最佳匹配余弦均值"之差（raw: gap_raw）
#   gap_q1/gap_q3           切点改成 1/3 与 2/3 的同一量
#   gap_med/gap_min         两半聚合方式换成中位数 / 最小值（raw: gap_med_raw / gap_min_raw）
#   halfsim   两半平均向量的 TF-IDF 余弦（raw: halfsim_raw），另有 _q1/_q3
#   halfsim_med/halfsim_min 两半 claim 两两余弦的中位数 / 最小值（单个余弦没有可替换的聚合，
#                           因此这三列是"把两半之间的相似度改成 claim 级聚合"后的版本）
#   oddgap    奇数句与偶数句两组"与论文最佳匹配余弦均值"之差（raw: oddgap_raw）
#   spread    本条评审内部 claim 两两余弦的均值（顺序无关；raw: spread_raw）
#   lenz      评审词数 log 后的论文内 z（raw: lenz_raw）
#   p10/lowfrac/gap* 等其余 S1/S3/S4/S5 组列（不进主案，供正文"也试过别的显式特征"一句）
#
# 元信息含：脚本与输入 SHA256、拟合范围、每列均值/标准差/极值/单列 AUC(真在前)、退化情形计数。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python make_feature_arms.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list data/all_papers.txt --lex_npz data/arm_weights/scores_all_tau1.npz \
#       --out data/arm_weights/feat_all.npz
#   # 句子粒度版（E 组用）：--min_claim_words 1 --lex_npz data/arm_weights/scores_all_sent1.npz \
#   #     --out data/arm_weights/feat_all_sent.npz
#   # IDF 拟合范围对照：--idf_scope train_only --out data/arm_weights/feat_all_idftrain.npz

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import roc_auc_score

import edge_weight as EW
import claim_segmenter as CS

TAU_LOW = 0.05          # 预注册：低匹配 claim 的阈值（TF-IDF 余弦尺度）
RARE_DF = 5             # 预注册：低频技术词的 df 上限
DUP_N = 8               # 预注册：篇内重复检测的 n-gram 长度
WORD = re.compile(r"[a-z][a-z\-]{2,}")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def content_words(text):
    toks = WORD.findall(str(text).lower())
    return [t for t in toks if t not in ENGLISH_STOP_WORDS]


def z_within_paper(vals, groups, eps=1e-6):
    # groups：论文分组的行下标列表（同一篇论文的评审；只有 1 条时该篇 z 记 0）
    z = np.zeros(len(vals), dtype=np.float64)
    for g in groups:
        v = vals[g]
        if len(g) < 2:
            continue
        sd = v.std(ddof=0)
        z[g] = (v - v.mean()) / (sd + eps) if sd > 0 else 0.0
    return z


def ngrams(tokens, n):
    return set(tuple(tokens[i:i + n]) for i in range(max(len(tokens) - n + 1, 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", default=None, help="论文 id 清单；不给则用全库")
    ap.add_argument("--lex_npz", required=True, help="词法档 npz（提供 z 与 s 的权威值；粒度必须与 --min_claim_words 一致）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_claim_words", type=int, default=5,
                    help="claim 定义：评审分句后保留至少这么多词的片段；1 = 句子粒度（不过滤短句）")
    ap.add_argument("--idf_scope", choices=["paper_all", "train_only"], default="paper_all",
                    help="论文侧语料的 df/IDF 用全库论文还是只用训练侧论文（后者是对照，检查语料统计是否构成杠杆）")
    ap.add_argument("--skip_s_groups", action="store_true", help="只算主案与内部一致性列（句子粒度版用）")
    ap.add_argument("--segmenter", choices=list(CS.SUPPORTED), default=CS.VERSION_DEFAULT,
                    help="claim 切分器版本（规格见 claim_segmenter.py）：v1=主线，v2=稳健性对照")
    args = ap.parse_args()
    EW.set_segmenter(args.segmenter)

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    if args.paper_list:
        want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
        df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)
    papers = sorted(df.Paper_id.unique().tolist())

    tr_p, _, _ = EW.split_papers(papers, args.seed)
    train_papers = set(tr_p)
    train_rows = set(df.index[df.Paper_id.isin(train_papers)].tolist())

    # 论文段落与 claim：与 edge_weight.py 逐行同口径
    paper_segments = {}
    for pid, txt in df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]].values:
        paper_segments[pid] = EW.sentences(txt, min_words=3)
    seg_list, seg_owner = [], []
    for pid in papers:
        for s in paper_segments[pid]:
            seg_list.append(s)
            seg_owner.append(pid)
    claims, claim_row = [], []
    for i, txt in enumerate(df["review_text"].values):
        for c in EW.sentences(txt, min_words=args.min_claim_words):
            claims.append(c)
            claim_row.append(i)
    claim_row = np.array(claim_row)

    fit_seg = [s for s, pid in zip(seg_list, seg_owner) if pid in train_papers]
    fit_claim = [c for c, r in zip(claims, claim_row) if r in train_rows]
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
    vec.fit(fit_seg + fit_claim)
    X_seg = vec.transform(seg_list)
    X_claim = vec.transform(claims)

    seg_by_paper = defaultdict(list)
    for j, pid in enumerate(seg_owner):
        seg_by_paper[pid].append(j)
    claim_by_row = defaultdict(list)
    for j, r in enumerate(claim_row):
        claim_by_row[r].append(j)

    n = len(df)
    s_mean = np.zeros(n)
    p10 = np.zeros(n)
    lowfrac = np.zeros(n)
    gap = np.zeros(n)
    halfsim = np.zeros(n)
    gap_q1 = np.zeros(n)      # 切点 1/3（稳健性对照）
    halfsim_q1 = np.zeros(n)
    gap_q3 = np.zeros(n)      # 切点 2/3（稳健性对照）
    halfsim_q3 = np.zeros(n)
    gap_med = np.zeros(n)     # 两半聚合方式：中位数
    gap_min = np.zeros(n)     # 两半聚合方式：最小值
    halfsim_med = np.zeros(n)  # 两半 claim 两两余弦的中位数
    halfsim_min = np.zeros(n)  # 两半 claim 两两余弦的最小值
    oddgap = np.zeros(n)
    spread = np.zeros(n)
    n_claims = np.zeros(n, dtype=np.int64)

    def pair_cos_block(A, B):
        # A、B 均为稀疏矩阵（行已 L2 归一化），返回 (len(A), len(B)) 的密集余弦矩阵
        return np.asarray((A @ B.T).todense(), dtype=np.float64)

    def halves(cidx, best, frac):
        cut = max(1, min(len(best) - 1, int(round(len(best) * frac))))
        g = best[:cut].mean() - best[cut:].mean()
        v1 = np.asarray(X_claim[cidx[:cut]].mean(axis=0)).ravel()
        v2 = np.asarray(X_claim[cidx[cut:]].mean(axis=0)).ravel()
        d = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        h = float(v1 @ v2 / d) if d > 0 else 0.0
        g_med = float(np.median(best[:cut]) - np.median(best[cut:]))
        g_min = float(best[:cut].min() - best[cut:].min())
        M = pair_cos_block(X_claim[cidx[:cut]], X_claim[cidx[cut:]])
        h_med = float(np.median(M)) if M.size else 0.0
        h_min = float(M.min()) if M.size else 0.0
        return g, h, g_med, g_min, h_med, h_min

    for i in range(n):
        cidx = claim_by_row.get(i, [])
        n_claims[i] = len(cidx)
        if not cidx:
            continue
        sidx = seg_by_paper[df.Paper_id.iat[i]]
        sim = (X_claim[cidx] @ X_seg[sidx].T).toarray()
        best = sim.max(axis=1)
        s_mean[i] = best.mean()
        p10[i] = np.percentile(best, 10)
        lowfrac[i] = float((best < TAU_LOW).mean())
        if len(best) >= 2:
            (gap[i], halfsim[i], gap_med[i], gap_min[i],
             halfsim_med[i], halfsim_min[i]) = halves(cidx, best, 0.5)
            g1, h1, _, _, _, _ = halves(cidx, best, 1.0 / 3.0)
            g3, h3, _, _, _, _ = halves(cidx, best, 2.0 / 3.0)
            gap_q1[i], halfsim_q1[i] = g1, h1
            gap_q3[i], halfsim_q3[i] = g3, h3
            odd, even = cidx[0::2], cidx[1::2]
            if len(odd) and len(even):
                oddgap[i] = float((X_claim[odd] @ X_seg[sidx].T).toarray().max(axis=1).mean()
                                  - (X_claim[even] @ X_seg[sidx].T).toarray().max(axis=1).mean())
        if len(best) >= 2:
            M = pair_cos_block(X_claim[cidx], X_claim[cidx])
            iu = np.triu_indices(len(cidx), k=1)
            spread[i] = float(M[iu].mean())

    # 长度列（论文内 z 化的 log 词数），用于排除"长度解释"
    words = np.array([len(str(t).split()) for t in df["review_text"].tolist()], dtype=float)
    logw = np.log1p(words)

    # 论文侧语料的 df/IDF（只用论文文本，不用标签）
    paper_docs = df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]]
    if args.idf_scope == "train_only":
        paper_docs = paper_docs[paper_docs.Paper_id.isin(train_papers)]
    paper_docs = paper_docs["paper_text"].tolist()
    df_count = Counter()
    for doc in paper_docs:
        df_count.update(set(content_words(doc)))
    N = len(paper_docs)

    def idf(t):
        return float(np.log((N + 1.0) / (1.0 + df_count.get(t, 0))))

    # 技术词阈值：论文侧词表 IDF 的中位数（语料固定，不随评审变化）
    vocab = [t for t, c in df_count.items() if c >= 1]
    idf_med = float(np.median([idf(t) for t in vocab])) if vocab else 0.0

    ground = np.zeros(n)
    spec_idf = np.zeros(n)
    spec_rare = np.zeros(n)
    spec_ovp = np.zeros(n)
    if not args.skip_s_groups:
        for i in range(n):
            ws = content_words(df["review_text"].iat[i])
            if not ws:
                continue
            idfs = np.array([idf(t) for t in ws])
            spec_idf[i] = idfs.mean()
            spec_rare[i] = float(np.mean([df_count.get(t, 0) <= RARE_DF for t in ws]))
            spec_ovp[i] = float(np.mean([df_count.get(t, 0) == 0 for t in ws]))
            abs_words = set(content_words(df["paper_text"].iat[i]))
            tech = [t for t in ws if idf(t) >= idf_med]
            if tech:
                w = np.array([idf(t) for t in tech])
                miss = np.array([t not in abs_words for t in tech], dtype=float)
                ground[i] = float((w * miss).sum() / w.sum())

    # 篇内排名、是否最短、篇内 8-gram 重复
    rank = np.zeros(n)
    short = np.zeros(n)
    dup8 = np.zeros(n)
    if not args.skip_s_groups:
        toks = [content_words(t) for t in df["review_text"].tolist()]
        for pid, gidx in df.groupby("Paper_id").indices.items():
            vals = s_mean[gidx]
            order = vals.argsort().argsort().astype(float)
            rank[gidx] = order / max(len(gidx) - 1, 1)
            wc = np.array([len(str(df["review_text"].iat[k]).split()) for k in gidx], dtype=float)
            short[gidx] = (wc == wc.min()).astype(float)
            grams = [ngrams(toks[k], DUP_N) for k in gidx]
            for a, k in enumerate(gidx):
                others = set()
                for b, k2 in enumerate(gidx):
                    if b != a:
                        others |= grams[b]
                if grams[a]:
                    dup8[k] = len(grams[a] & others) / float(len(grams[a]))

    lex = np.load(args.lex_npz, allow_pickle=False)
    lex_lookup = {int(r): i for i, r in enumerate(lex["row_id"].astype(np.int64))}
    order = np.array([lex_lookup[int(r)] for r in df["_row_id"].to_numpy()])
    z_lex = lex["z"].astype(np.float64)[order]
    s_lex = lex["s"].astype(np.float64)[order]
    loo = lex["z_loo"].astype(np.float64)[order]

    paper_ids = df.Paper_id.to_numpy()
    groups = list(df.groupby("Paper_id").indices.values())   # 论文分组（同篇评审的行下标），z 标准化与退化计数共用
    zcols = {
        "gap": gap, "halfsim": halfsim, "gap_q1": gap_q1, "halfsim_q1": halfsim_q1,
        "gap_q3": gap_q3, "halfsim_q3": halfsim_q3, "gap_med": gap_med, "gap_min": gap_min,
        "halfsim_med": halfsim_med, "halfsim_min": halfsim_min, "oddgap": oddgap, "spread": spread,
        "lenz": logw,
    }
    rawcols = {k: v for k, v in zcols.items()}
    cols = {}
    for k, v in zcols.items():
        cols[k] = z_within_paper(v, groups)
    if not args.skip_s_groups:
        cols.update({
            "p10": z_within_paper(p10, groups),
            "lowfrac": z_within_paper(lowfrac, groups),
            "ground": z_within_paper(ground, groups),
            "spec_idf": z_within_paper(spec_idf, groups),
            "spec_rare": z_within_paper(spec_rare, groups),
            "spec_ovp": z_within_paper(spec_ovp, groups),
            "rank": z_within_paper(rank, groups),
            "short": z_within_paper(short, groups),
            "dup8": z_within_paper(dup8, groups),
        })

    lab = df["label"].to_numpy().astype(int)

    # 退化情形计数（不允许静默填 0）
    single_review_papers = [g for g in groups if len(g) < 2]
    single_rows = int(sum(len(g) for g in single_review_papers))
    degenerate = {
        "n_rows": int(n),
        "rows_with_zero_claims": int((n_claims == 0).sum()),
        "rows_with_one_claim": int((n_claims == 1).sum()),
        "rows_with_lt2_claims": int((n_claims < 2).sum()),
        "papers_with_single_review": int(len(single_review_papers)),
        "rows_in_single_review_papers": single_rows,
        "share_rows_in_single_review_papers": float(single_rows / n) if n else 0.0,
        "note": "只有 1 条评审的论文其 z 记 0（沿用 edge_weight.py 口径）；claim<2 的行 gap/halfsim/spread/oddgap 全记 0",
        "claim_count_median": float(np.median(n_claims)),
        "claim_count_p10": float(np.percentile(n_claims, 10)),
        "claim_count_max": int(n_claims.max()),
    }

    stats = {}
    for k, v in sorted(cols.items()):
        stats[k] = {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
                    "max": float(v.max()), "auc_true_first": float(roc_auc_score(1 - lab, v))}
    for k, v in sorted(rawcols.items()):
        stats[k + "_raw"] = {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
                             "max": float(v.max()), "auc_true_first": float(roc_auc_score(1 - lab, v))}

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.basename(os.path.abspath(__file__)),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "reused": {"edge_weight.py": sha256_file(EW.__file__)},
        "csv_sha256": sha256_file(args.csv),
        "paper_list": args.paper_list,
        "paper_list_sha256": sha256_file(args.paper_list) if args.paper_list else None,
        "lex_npz": os.path.abspath(args.lex_npz), "lex_npz_sha256": sha256_file(args.lex_npz),
        "tau_low": TAU_LOW, "rare_df": RARE_DF, "dup_n": DUP_N,
        "min_claim_words": args.min_claim_words,
        "segmenter": args.segmenter,
        "segmenter_sha256": sha256_file(CS.__file__),
        "granularity": "sentence(min_words=1)" if args.min_claim_words == 1 else "claim(min_words=%d)" % args.min_claim_words,
        "idf_scope": args.idf_scope,
        "idf_median_paper_corpus": idf_med, "n_paper_docs": N,
        "n_papers": len(papers), "n_claims": int(len(claims)), "n_segments": len(seg_list),
        "split_seed": args.seed, "train_papers": len(train_papers),
        "columns": ["z", "s_raw", "loo"] + sorted(cols) + sorted(k + "_raw" for k in rawcols),
        "degenerate": degenerate,
        "column_stats": stats,
        "note": ("论文侧 title+abstract；除 z/s_raw/loo/*_raw 外都按论文内 z 标准化；"
                 "z 与 s 直接沿用词法缓存保证逐位一致；IDF 只用论文侧语料（scope=%s）" % args.idf_scope),
        "sanity": {
            "max_abs_diff_s_vs_lex_cache": float(np.max(np.abs(s_mean - s_lex))),
            "auc_s_true_first": float(roc_auc_score(1 - lab, s_mean)),
            "auc_z_true_first": float(roc_auc_score(1 - lab, z_lex)),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {"row_id": df["_row_id"].to_numpy().astype(np.int64),
               "z": z_lex.astype(np.float32), "s_raw": s_lex.astype(np.float32),
               "loo": loo.astype(np.float32),
               "meta_json": np.array(json.dumps(meta, ensure_ascii=False))}
    for k, v in cols.items():
        payload[k] = v.astype(np.float32)
    for k, v in rawcols.items():
        payload[k + "_raw"] = v.astype(np.float32)

    np.savez_compressed(args.out, **payload)

    print("写出 %s（%.1f KB）" % (os.path.abspath(args.out), os.path.getsize(args.out) / 1e3))
    print("行 %d | 论文 %d | claim %d | 粒度 %s | IDF scope %s（论文文档 %d，阈值 %.4f）"
          % (n, len(papers), len(claims), meta["granularity"], args.idf_scope, N, idf_med))
    print("与词法缓存的自查：s 最大差 %.2e（应为 0 附近）| s 的 AUC(真在前) %.4f | 缓存 z 的 AUC %.4f"
          % (meta["sanity"]["max_abs_diff_s_vs_lex_cache"], meta["sanity"]["auc_s_true_first"],
             meta["sanity"]["auc_z_true_first"]))
    print("退化：claim=0 的行 %d；claim<2 的行 %d；只有 1 条评审的论文 %d 篇（%d 行，占 %.4f）"
          % (degenerate["rows_with_zero_claims"], degenerate["rows_with_lt2_claims"],
             degenerate["papers_with_single_review"], degenerate["rows_in_single_review_papers"],
             degenerate["share_rows_in_single_review_papers"]))
    print("%-16s %8s %8s %8s %10s" % ("列", "均值", "标准差", "极值范围", "AUC(真在前)"))
    for k in sorted(cols):
        st = stats[k]
        print("%-16s %+8.4f %8.4f %8.4f %10.4f"
              % (k, st["mean"], st["std"], max(abs(st["min"]), abs(st["max"])), st["auc_true_first"]))
    print("%-16s %+8.4f %8.4f %8.4f %10.4f" % ("s_raw", s_mean.mean(), s_mean.std(),
                                               max(abs(s_mean.min()), abs(s_mean.max())),
                                               roc_auc_score(1 - lab, s_mean)))


if __name__ == "__main__":
    main()
