# 内部一致性的语义版：用闸门 2 缓存里的句向量（bge-base）替代 TF-IDF，算同族的几个量。
# 与 make_feature_arms.py 的 claim/segment 口径一致（claim=评审分句 min_words=5，segment=论文分句 min_words=3），
# 顺序也必须一致，脚本会核对数量（claim 48447、segment 2529）。
#   sem_halfsim 两半平均向量的余弦（位置切分）
#   sem_gap     两半各自"与论文最佳匹配余弦"的均值之差（位置切分）
#   sem_oddgap  奇数句与偶数句两组的"与论文最佳匹配余弦"均值之差（非位置切分）
#   sem_spread  本条评审内部 claim 两两余弦的均值（非位置切分，衡量整条评审内部是否同质）
# 输出 npz 供图上注入（列名即键名），并打印按来源的分布做机制核对。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python semantic_consistency.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt \
#       --cache_dir data/gate2_cache --lex_npz data/arm_weights/feat1.npz \
#       --out data/arm_weights/feat_sem.npz

import argparse
import glob
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import edge_weight as EW


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def z_within_paper(vals, paper_ids, eps=1e-6):
    z = np.zeros(len(vals))
    for pid, g in pd.Series(np.arange(len(vals))).groupby(np.asarray(paper_ids)).indices.items():
        v = vals[g]
        if len(g) < 2:
            continue
        sd = v.std(ddof=0)
        if sd > 0:
            z[g] = (v - v.mean()) / (sd + eps)
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", default=None, help="论文 id 清单；不给则用全库")
    ap.add_argument("--cache_dir", default="data/full_cache")
    ap.add_argument("--lex_npz", default=None, help="词法版 feat npz，用来把 z 等列一起带出去做组合臂")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_claim_words", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    if args.paper_list:
        want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
        df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)
    papers = sorted(df.Paper_id.unique().tolist())

    seg_list, seg_owner = [], []
    for pid, txt in df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]].values:
        for s in EW.sentences(txt, min_words=3):
            seg_list.append(s)
            seg_owner.append(pid)
    claims, claim_row = [], []
    for i, txt in enumerate(df["review_text"].values):
        for c in EW.sentences(txt, min_words=args.min_claim_words):
            claims.append(c)
            claim_row.append(i)
    claim_row = np.array(claim_row)

    cand = sorted(glob.glob(os.path.join(args.cache_dir, "emb_BAAI_bge*.npz")))
    if not cand:
        raise SystemExit("缓存里没有 bge 句向量")
    emb_path = cand[0]
    E = np.load(emb_path, allow_pickle=False)
    C, S = E["claims"].astype(np.float32), E["segments"].astype(np.float32)
    print("句向量缓存 %s：claims %s / segments %s" % (os.path.basename(emb_path), C.shape, S.shape))
    if C.shape[0] != len(claims) or S.shape[0] != len(seg_list):
        raise SystemExit("缓存与重建的 claim/segment 数量不一致（%d/%d 对 %d/%d），拒绝继续"
                         % (C.shape[0], S.shape[0], len(claims), len(seg_list)))

    # 归一化后余弦就是点积
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    Sn = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    seg_by_paper = defaultdict(list)
    for j, pid in enumerate(seg_owner):
        seg_by_paper[pid].append(j)
    claim_by_row = defaultdict(list)
    for j, r in enumerate(claim_row):
        claim_by_row[r].append(j)

    n = len(df)
    sem_halfsim = np.zeros(n)
    sem_gap = np.zeros(n)
    sem_oddgap = np.zeros(n)
    sem_spread = np.zeros(n)
    for i in range(n):
        cidx = claim_by_row.get(i, [])
        if not cidx:
            continue
        Sx = Sn[seg_by_paper[df.Paper_id.iat[i]]]
        best = (Cn[cidx] @ Sx.T).max(axis=1)          # 每条 claim 与本篇论文的最佳匹配
        cut = max(1, len(cidx) // 2)
        if len(cidx) >= 2:
            v1 = Cn[cidx[:cut]].mean(axis=0)
            v2 = Cn[cidx[cut:]].mean(axis=0)
            sem_halfsim[i] = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
            sem_gap[i] = float(best[:cut].mean() - best[cut:].mean())
            odd, even = cidx[0::2], cidx[1::2]
            if len(odd) and len(even):
                sem_oddgap[i] = float((Cn[odd] @ Sx.T).max(axis=1).mean()
                                      - (Cn[even] @ Sx.T).max(axis=1).mean())
        if len(cidx) >= 3:
            M = Cn[cidx] @ Cn[cidx].T
            iu = np.triu_indices(len(cidx), k=1)
            sem_spread[i] = float(M[iu].mean())

    paper_ids = df.Paper_id.to_numpy()
    cols = {
        "sem_halfsim": z_within_paper(sem_halfsim, paper_ids),
        "sem_gap": z_within_paper(sem_gap, paper_ids),
        "sem_oddgap": z_within_paper(sem_oddgap, paper_ids),
        "sem_spread": z_within_paper(sem_spread, paper_ids),
    }
    lab = df["label"].to_numpy().astype(int)

    print()
    print("== 原始值按来源的中位数（与词法版的形式对齐，便于比较）==")
    tmp = pd.DataFrame({"src": df["source"].astype(str), "label": lab,
                        "halfsim": sem_halfsim, "gap": sem_gap, "oddgap": sem_oddgap, "spread": sem_spread,
                        "words": df["review_text"].str.split().str.len()})
    print(tmp.groupby(["src", "label"])[["words", "halfsim", "gap", "oddgap", "spread"]].median().to_string())
    print()
    print("== 单列判别力（roc_auc_score(y, col)，>0.5 表示该列在假评审上更高）==")
    for k, v in cols.items():
        raw = {"sem_halfsim": sem_halfsim, "sem_gap": sem_gap, "sem_oddgap": sem_oddgap,
               "sem_spread": sem_spread}[k]
        s = float(roc_auc_score(lab, raw))
        print("  %-12s 判别力 %.4f（signed %+0.3f，%s）| 与词长 Spearman %+0.3f"
              % (k, max(s, 1 - s), s, "假更高" if s > 0.5 else "真更高",
                 pd.Series(raw).corr(pd.Series(tmp["words"]), method="spearman")))

    payload = {"row_id": df["_row_id"].to_numpy().astype(np.int64)}
    if args.lex_npz:
        L = np.load(args.lex_npz, allow_pickle=False)
        order = {int(r): i for i, r in enumerate(L["row_id"].astype(np.int64))}
        idx = np.array([order[int(r)] for r in df["_row_id"].to_numpy()])
        for k in ("z", "gap", "halfsim", "gap_q1", "halfsim_q1", "gap_q3", "halfsim_q3", "lenz"):
            if k in L:
                payload[k] = L[k][idx]
    for k, v in cols.items():
        payload[k] = v.astype(np.float32)
    # 未标准化的原始量：掺半压力集要同时报 raw 与论文内 z 两版
    raws = {"sem_halfsim": sem_halfsim, "sem_gap": sem_gap, "sem_oddgap": sem_oddgap,
            "sem_spread": sem_spread}
    for k, v in raws.items():
        payload[k + "_raw"] = v.astype(np.float32)
    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.basename(os.path.abspath(__file__)),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "emb_cache": os.path.abspath(emb_path), "emb_cache_sha256": sha256_file(emb_path),
        "n_claims": len(claims), "n_segments": len(seg_list), "n_rows": n,
        "min_claim_words": args.min_claim_words,
        "columns": sorted(cols) + sorted(k + "_raw" for k in raws)
                   + (["z", "gap", "halfsim", "lenz"] if args.lex_npz else []),
        "column_stats": {k: {"mean": float(np.mean(v)), "std": float(np.std(v)),
                             "min": float(np.min(v)), "max": float(np.max(v)),
                             "auc_true_first": float(roc_auc_score(1 - lab, v))}
                         for k, v in list(cols.items()) + [(k + "_raw", v) for k, v in raws.items()]},
        "note": "语义版内部一致性；bge-base 句向量，余弦用归一化点积；z 列按论文内 z 标准化，_raw 列为原始量",
    }
    payload["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print()
    print("写出 %s（%.1f KB）" % (os.path.abspath(args.out), os.path.getsize(args.out) / 1e3))


if __name__ == "__main__":
    main()
