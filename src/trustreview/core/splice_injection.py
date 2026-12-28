# 拼接注入实验：自己造拼接，检验这几个量抓的是"混了不同来源"这个操作，还是我们数据集的标签。
# 四种变体（同一组真评审 A、B，来自不同论文；所有句子都来自 A 或 B，故可直接查闸门 2 的句向量缓存）：
#   original    A 原样
#   shuffle     A 的句子顺序随机打乱（词表、长度、作者不变，只毁掉顺序）
#   splice      A 的前半 + B 的后半（位置式拼接）
#   interleave  A 与 B 的句子交替排列（非位置式拼接，位置切分抓不到接缝）
# 每个变体算（都对照"这篇论文 A"的摘要段落）：
#   halfsim    前半与后半平均向量的余弦（位置式）
#   oddgap     奇数句与偶数句两组"与论文最佳匹配余弦"均值之差（非位置式）
#   spread     本条评审内部两两余弦均值（非位置式，越接近 1 越同质）
#   bestmean   每条 claim 与论文最佳匹配余弦的均值（就是现有词法分数的形态）
# 报告各变体中位数与"拼接 vs 对照"的 AUC，词法与语义两套都跑。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python splice_injection.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt \
#       --cache_dir data/gate2_cache --n_pairs 300

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

import edge_weight as EW

VARIANTS = ("original", "shuffle", "splice", "interleave")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--cache_dir", default="data/gate2_cache")
    ap.add_argument("--n_pairs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_sem", action="store_true",
                    help="只跑词法版、不加载句向量缓存。用途：复核归档的词法数字时，"
                         "手边的缓存口径与当前 paper_list 不一致也能跑（缓存条数必须与重建完全一致，"
                         "换 paper_list 就会对不上）")
    ap.add_argument("--out", default=None, help="把逐对明细存成 json（便于复核与归档）")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
    df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)
    papers = sorted(df.Paper_id.unique().tolist())

    # 与 semantic_consistency.py 完全一致的 claim / segment 顺序，用于对齐缓存
    seg_list, seg_owner = [], []
    for pid, txt in df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]].values:
        for s in EW.sentences(txt, min_words=3):
            seg_list.append(s)
            seg_owner.append(pid)
    claims, claim_row = [], []
    for i, txt in enumerate(df["review_text"].values):
        for c in EW.sentences(txt, min_words=5):
            claims.append(c)
            claim_row.append(i)
    claim_row = np.array(claim_row)

    Cn = Sn = None
    if not args.no_sem:
        E = np.load(sorted(glob.glob(os.path.join(args.cache_dir, "emb_BAAI_bge*.npz")))[0], allow_pickle=False)
        C, S = E["claims"].astype(np.float32), E["segments"].astype(np.float32)
        if C.shape[0] != len(claims) or S.shape[0] != len(seg_list):
            raise SystemExit("缓存与重建数量不一致（%d/%d 对 %d/%d）" % (C.shape[0], S.shape[0], len(claims), len(seg_list)))
        Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
        Sn = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    else:
        print("（--no_sem：只跑词法版，不加载句向量缓存）")
    seg_by_paper = defaultdict(list)
    for j, pid in enumerate(seg_owner):
        seg_by_paper[pid].append(j)
    row_claims = defaultdict(list)
    for j, r in enumerate(claim_row):
        row_claims[int(r)].append(j)

    tvec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
    tvec.fit(claims)

    real = df[(df.label == 0) & (df.source.astype(str) == "original_review")].copy()
    real["n_claim"] = [len(row_claims.get(int(i), [])) for i in real.index]
    pool = real[real.n_claim >= 8]
    print("可用于造拼接的真评审 %d 条（至少 8 条 claim）" % len(pool))

    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(pool))
    half = len(order) // 2
    pairs = []
    for a, b in zip(order[:half], order[half:]):
        ra, rb = pool.iloc[a], pool.iloc[b]
        if ra.Paper_id == rb.Paper_id:
            continue
        pairs.append((int(ra.name), int(rb.name)))
        if len(pairs) >= args.n_pairs:
            break
    print("构造 %d 组（A、B 来自不同论文）" % len(pairs))

    def measures(idx_list, paper_id, use_sem):
        idx = np.array(idx_list)
        if use_sem:
            V, Sx = Cn[idx], Sn[seg_by_paper[paper_id]]
        else:
            X = tvec.transform([claims[j] for j in idx])
            V = np.asarray(X.todense(), dtype=np.float64)
            Sx = np.asarray(tvec.transform([seg_list[j] for j in seg_by_paper[paper_id]]).todense())
            nv = np.linalg.norm(V, axis=1, keepdims=True)
            V = V / np.where(nv == 0, 1, nv)
            ns = np.linalg.norm(Sx, axis=1, keepdims=True)
            Sx = Sx / np.where(ns == 0, 1, ns)
        best = (V @ Sx.T).max(axis=1)
        cut = max(1, len(idx) // 2)
        v1, v2 = V[:cut].mean(axis=0), V[cut:].mean(axis=0)
        d = np.linalg.norm(v1) * np.linalg.norm(v2)
        halfsim = float(v1 @ v2 / d) if d > 0 else 0.0
        odd, even = V[0::2], V[1::2]
        oddgap = float((odd @ Sx.T).max(axis=1).mean() - (even @ Sx.T).max(axis=1).mean()) if len(odd) and len(even) else 0.0
        M = V @ V.T
        iu = np.triu_indices(len(idx), k=1)
        spread = float(M[iu].mean()) if len(idx) >= 3 else 0.0
        return {"halfsim": halfsim, "oddgap": oddgap, "spread": spread, "bestmean": float(best.mean())}

    rows = []
    for ra, rb in pairs:
        ia, ib = row_claims[int(ra)], row_claims[int(rb)]
        pa = df.Paper_id.iat[int(ra)]
        ha, hb = len(ia) // 2, len(ib) // 2
        if ha < 3 or hb < 3:
            continue
        inter = [x for pair in zip(ia[:ha], ib[hb:]) for x in pair]
        variants = {"original": ia, "shuffle": list(rng.permutation(ia)),
                    "splice": ia[:ha] + ib[hb:], "interleave": inter}
        rec = {"pair": "%s|%s" % (ra, rb)}
        for name, idxs in variants.items():
            tags = (("lex", False),) if args.no_sem else (("sem", True), ("lex", False))
            for tag, use_sem in tags:
                m = measures(idxs, pa, use_sem)
                for k, v in m.items():
                    rec["%s_%s_%s" % (tag, name, k)] = v
        # 长度（按词数）用于核对变体间长度是否可比
        rec["words_original"] = sum(len(claims[j].split()) for j in ia)
        rec["words_splice"] = sum(len(claims[j].split()) for j in (ia[:ha] + ib[hb:]))
        rec["words_interleave"] = rec["words_splice"]
        rec["words_shuffle"] = rec["words_original"]
        rows.append(rec)
    R = pd.DataFrame(rows)
    print()
    print("== 变体长度核对（中位词数）：original %.0f / shuffle %.0f / splice %.0f / interleave %.0f ==" % (
        R.words_original.median(), R.words_shuffle.median(), R.words_splice.median(),
        R.words_interleave.median()))
    print()
    for tag, label in ((("lex", "词法版（TF-IDF）"),) if args.no_sem
                       else (("sem", "语义版（bge）"), ("lex", "词法版（TF-IDF）"))):
        print("== %s 各变体中位数 ==" % label)
        cols = ["%s_%s_%s" % (tag, v, k) for v in VARIANTS for k in ("halfsim", "oddgap", "spread", "bestmean")]
        sub = R[cols].median().to_frame().T
        sub.index = [label]
        print(sub.to_string())
        print("  -- 可分性（正类=拼接）--")
        for m in ("halfsim", "oddgap", "spread", "bestmean"):
            for other in ("original", "shuffle"):
                y = np.r_[np.ones(len(R)), np.zeros(len(R))]
                s = np.r_[R["%s_splice_%s" % (tag, m)].values, R["%s_%s_%s" % (tag, other, m)].values]
                auc_sp = roc_auc_score(y, s)
                s2 = np.r_[R["%s_interleave_%s" % (tag, m)].values, R["%s_%s_%s" % (tag, other, m)].values]
                auc_il = roc_auc_score(y, s2)
                print("     %-9s splice vs %-8s AUC %.4f | interleave vs %-8s AUC %.4f"
                      % (m, other, auc_sp, other, auc_il))
        print()
    if args.out:
        import json as _json
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            _json.dump({"n_pairs": int(len(R)), "seed": args.seed, "paper_list": args.paper_list,
                        "no_sem": bool(args.no_sem),
                        "median_words": {"original": float(R.words_original.median()),
                                         "shuffle": float(R.words_shuffle.median()),
                                         "splice": float(R.words_splice.median()),
                                         "interleave": float(R.words_interleave.median())},
                        "records": R.to_dict(orient="records")}, fh, ensure_ascii=False)
            fh.write("\n")
        print("逐对明细 -> %s（%d 组）" % (args.out, len(R)))


if __name__ == "__main__":
    main()
