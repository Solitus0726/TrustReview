"""按闸门 3 的臂定义，从闸门 2 的缓存导出各臂的边权 npz。

臂与打分项（口径见 小样本实验方案.md §5，符号见 实验方案.md §4.3/§4.4）：
  W1  词法档：s = 每条评审各 claim 最佳匹配的 TF-IDF 余弦均值（已有 scores_A_tau1.npz，本脚本可选重算）
  W2  稠密档：s = 同一算法，但余弦用 bge-base 的句向量
  W3  NLI 档：s = −mean(P(矛盾))（取一致性方向：矛盾越高越可疑），P(矛盾) 取每条 claim 最佳匹配摘要句
  W4  融合档：s = mean(cos_bge · P(蕴含) − λ · P(矛盾))
  W11 随机档：把 W4（或指定源）的 z 在**同一篇论文内**置换
  W12 长度档：s = +log(评审词数)（小样本子集按词 AUC 0.4754、正类=假 ⇒ 假略短，故 +log 与标签同向）

所有臂统一按"越高越可信"的方向导出：z = 论文内标准化，w = 论文内 softmax(z/τ)，w(p→r) 恒为 1。
输出的 npz 与 edge_weight.py 同 schema（row_id/s/z/w/meta_json），可直接喂给
`main.py --edge_weight <npz> --edge_feature <npz>`。

用法（服务器，工作目录 ~/trustreview/proj）：
  python build_arm_weights.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
      --paper_list /workspace/trustreview/results/small400-sample.txt \
      --cache_dir data/gate2_cache --out_dir data/arm_weights --tau 1.0
"""

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

import gate2_signal as G

NLI_NAME = "cross-encoder/nli-deberta-v3-base"
DENSE_NAME = "BAAI/bge-base-en-v1.5"


def within_paper_z_and_w(s, paper_ids, tau, eps=1e-6):
    z = np.zeros(len(s), dtype=np.float64)
    w = np.ones(len(s), dtype=np.float64)
    single = 0
    for pid, gidx in pd.Series(np.arange(len(s))).groupby(np.asarray(paper_ids)).indices.items():
        vals = s[gidx]
        if len(gidx) < 2:
            single += 1
            z[gidx] = 0.0
            w[gidx] = 1.0 / len(gidx)
            continue
        mu, sd = vals.mean(), vals.std(ddof=0)
        z[gidx] = (vals - mu) / (sd + eps)
        e = np.exp(z[gidx] / tau)
        w[gidx] = e / e.sum()
    return z, w, single


def save_arm(out_dir, arm, row_id, s, z, w, meta):
    path = os.path.join(out_dir, "{}.npz".format(arm))
    np.savez_compressed(path, row_id=row_id.astype(np.int64), s=s.astype(np.float32),
                        z=z.astype(np.float32), w=w.astype(np.float32),
                        meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
    print("  {}: s 均值 {:.4f} / z std {:.3f} / w 均值 {:.4f} -> {}".format(
        arm, float(s.mean()), float(z.std()), float(w.mean()), path))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--cache_dir", default=os.path.join("data", "gate2_cache"))
    ap.add_argument("--out_dir", default=os.path.join("data", "arm_weights"))
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0, help="W4 融合式里矛盾项的权重")
    ap.add_argument("--seed", type=int, default=0, help="W11 置换用的种子")
    ap.add_argument("--min_claim_words", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))   # 先记原始 CSV 行号，再按清单过滤（图上的 review.row_id 来自全量 CSV）
    with open(args.paper_list, encoding="utf-8") as f:
        want = [ln.strip() for ln in f if ln.strip()]
    df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)
    row_id = df["_row_id"].to_numpy()
    paper_ids = df.Paper_id.to_numpy()
    n = len(df)

    claims, claim_row = [], []
    for i, txt in enumerate(df["review_text"].values):
        for c in G.sentences(txt, args.min_claim_words):
            claims.append(c)
            claim_row.append(i)
    claim_row = np.array(claim_row, dtype=np.int64)
    segs, seg_paper = [], []
    for pid, txt in df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]].values:
        for s in G.sentences(txt, min_words=3):
            segs.append(s)
            seg_paper.append(pid)
    claim_paper = paper_ids[claim_row]
    print("评审 {} 条 / claim {} 条 / 摘要段落 {} 条".format(n, len(claims), len(segs)))

    nz = np.load(os.path.join(args.cache_dir, "nli_{}.npz".format(G.slug(NLI_NAME))), allow_pickle=False)
    ent1, con1 = nz["top1_dectx_ent"].astype(np.float64), nz["top1_dectx_con"].astype(np.float64)
    emb = np.load(os.path.join(args.cache_dir, "emb_{}.npz".format(G.slug(DENSE_NAME))), allow_pickle=False)
    cos_dense, _ = G.best_cosine(emb["claims"], claim_paper, emb["segments"], np.array(seg_paper),
                                 sorted(df.Paper_id.unique().tolist()))
    cos_dense = cos_dense.astype(np.float64)

    meta_common = {"created_at": datetime.now().isoformat(timespec="seconds"),
                   "tau": args.tau, "min_claim_words": args.min_claim_words,
                   "n_reviews": n, "n_claims": len(claims), "n_segment": len(segs),
                   "direction": "一致性分（越高越可信）", "features": "z 可作评审特征（--edge_feature）"}

    # W1 词法档沿用已产出的 A 档缓存（同一口径：TF-IDF 余弦、仅训练侧 fit）
    print("各臂导出：")
    a_path = os.path.join("data", "small400", "scores_A_tau1.npz")
    if os.path.isfile(a_path):
        za = np.load(a_path, allow_pickle=False)
        a_meta = json.loads(str(za["meta_json"]))
        s1 = za["s"].astype(np.float64)
        z1, w1, single = within_paper_z_and_w(s1, paper_ids, args.tau)
        save_arm(args.out_dir, "W1_lexical", row_id, s1, z1, w1,
                 {**meta_common, "arm": "W1", "term": "TF-IDF 余弦（词法档）",
                  "source": os.path.abspath(a_path), "source_meta": a_meta, "single_review_papers": single})
    else:
        print("  跳过 W1：{} 不存在（先在 code/ 里跑 edge_weight.py 产出）".format(a_path))

    # W2 稠密档
    s2, _ = G.aggregate_to_review(claim_row, n, cos_dense)
    z2, w2, single2 = within_paper_z_and_w(s2, paper_ids, args.tau)
    save_arm(args.out_dir, "W2_dense", row_id, s2, z2, w2,
             {**meta_common, "arm": "W2", "term": "cos（{} 句向量）".format(DENSE_NAME),
              "encoder": DENSE_NAME, "single_review_papers": single2})

    # W3 NLI 档：矛盾项取负号（一致性方向）
    s3, _ = G.aggregate_to_review(claim_row, n, -con1)
    z3, w3, single3 = within_paper_z_and_w(s3, paper_ids, args.tau)
    save_arm(args.out_dir, "W3_nli", row_id, s3, z3, w3,
             {**meta_common, "arm": "W3", "term": "−P(矛盾)", "nli": NLI_NAME,
              "note": "闸门 2 冻结项；AUC(正类=真) z 口径 0.6137", "single_review_papers": single3})

    # W4 融合档：cos·P(蕴含) − λ·P(矛盾)（本身已是一致性方向）
    s4, _ = G.aggregate_to_review(claim_row, n, cos_dense * ent1 - args.lam * con1)
    z4, w4, single4 = within_paper_z_and_w(s4, paper_ids, args.tau)
    save_arm(args.out_dir, "W4_fusion", row_id, s4, z4, w4,
             {**meta_common, "arm": "W4", "term": "cos·P(蕴含) − λ·P(矛盾)", "lam": args.lam,
              "encoder": DENSE_NAME, "nli": NLI_NAME, "single_review_papers": single4})

    # W11 随机档：同一篇论文内置换 W4 的 z
    rng = np.random.RandomState(args.seed)
    z11 = z4.copy()
    for pid, gidx in pd.Series(np.arange(n)).groupby(paper_ids).indices.items():
        if len(gidx) > 1:
            z11[gidx] = z4[rng.permutation(gidx)]
    w11 = w4.copy()
    for pid, gidx in pd.Series(np.arange(n)).groupby(paper_ids).indices.items():
        e = np.exp(z11[gidx] / args.tau)
        w11[gidx] = e / e.sum()
    save_arm(args.out_dir, "W11_random", row_id, s4, z11, w11,
             {**meta_common, "arm": "W11", "term": "同论文内置换 W4 的 z", "perm_seed": args.seed})

    # W12 长度档：+log(词数)（小样本子集按词 AUC 0.4754、正类=假 ⇒ 假略短，故 +log 与标签同向）
    wc = df["review_text"].str.split().str.len().to_numpy().astype(np.float64)
    s12 = np.log(np.clip(wc, 1, None))
    z12, w12, single12 = within_paper_z_and_w(s12, paper_ids, args.tau)
    save_arm(args.out_dir, "W12_length", row_id, s12, z12, w12,
             {**meta_common, "arm": "W12", "term": "+log(评审词数)",
              "note": "方向按本子集 0.4754（正类=假）取 +log；主表全量方向相反，需在报告里说明"})

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"created_at": meta_common["created_at"], "tau": args.tau, "lam": args.lam,
                   "csv": os.path.abspath(args.csv), "paper_list": os.path.abspath(args.paper_list),
                   "cache_dir": os.path.abspath(args.cache_dir),
                   "arms": sorted(os.path.basename(p) for p in os.listdir(args.out_dir) if p.endswith(".npz")),
                   "note": "W0 与工程对照用 --edge_weight ones，不需要 npz"},
                  f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("清单: {}".format(os.path.abspath(os.path.join(args.out_dir, "manifest.json"))))


if __name__ == "__main__":
    main()
