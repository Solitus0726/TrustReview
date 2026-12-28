"""离线一致性打分与边权计算（信号 A：词法档，对应臂 W1）。

按 边权重计算改进方案.md 的定义：

    s(r,p)  = (1/m) · Σ_i [ cos_i · q_i · P_i(支撑) − λ · P_i(矛盾) ]
    z(r,p)  = ( s(r,p) − μ_p ) / ( σ_p + ε )          # 论文内相对化
    w(r→p)  = exp(z/τ) / Σ_{r'∈p} exp(z(r')/τ)         # 论文内 softmax；w(p→r) = 1

符号跟 实验方案.md §4.3/§4.4 对齐：`cos_i` 是第 i 条 claim 与它最佳匹配论文段落的余弦，
`q_i` 是检索质量权重（默认 1），`P_i(支撑)`/`P_i(矛盾)` 是 NLI 的蕴含/矛盾概率。
本脚本实现的是**信号 A（词法档）**：没有 NLI，`cos_i` 用 TF-IDF 余弦，`P_i(支撑)`/`P_i(矛盾)`
两项都不参与，`q_i` 全 1；对应臂 W1。信号 B（稠密档，`cos_i` 换成句向量）对应 W2，
由 build_arm_weights.py 从缓存导出，本脚本不产出；信号 C（NLI）见 实验方案.md §4.4。

方向约定：输出里的 `s`/`z` 是**一致性分**（越高越可信）。本子集上词法余弦与标签是**弱同向**的
（可信那一类的词法重合反而略高：s 的 AUC 正类=真 0.5935、正类=假 0.4065），但判别力弱，
所以本档只能当"下界基线"，不能拿它当主信号；转成边权前按方向标记决定符号（见 实验方案.md §4.5）。

输出 npz（供 build_merged_graph.py 与 main.py 读取），键：
    row_id  评审对应的 CSV 行号（对齐用）
    s       一致性原始分
    z       论文内相对化分
    z_loo   留一版相对化分（算 μ/σ 时排除自己）
    w       review→paper 边权
    meta_json  元信息（档位、τ、λ、ε、k、拟合范围、CSV 与脚本哈希等）

用法（工作目录为本目录）：
  python edge_weight.py --csv <只读 CSV 路径> --paper_list ../results/small400-sample.txt \
      --out data/small400/scores_A.npz --tau 1.0
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import claim_segmenter as CS

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
SEGMENTER_VERSION = CS.VERSION_DEFAULT


def set_segmenter(version):
    # claim 切分器规格见 claim_segmenter.py；默认 v1（主线），v2 只作稳健性对照
    global SEGMENTER_VERSION
    if version not in CS.SUPPORTED:
        raise ValueError("未知切分器版本：%s" % version)
    SEGMENTER_VERSION = version


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=os.path.dirname(os.path.abspath(__file__)),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def split_papers(paper_ids, seed, ratios=(0.70, 0.15, 0.15)):
    papers = np.array(sorted(paper_ids))
    np.random.RandomState(seed).shuffle(papers)
    n = len(papers)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    return papers[:n_train].tolist(), papers[n_train:n_train + n_val].tolist(), papers[n_train + n_val:].tolist()


def sentences(text, min_words=5):
    return CS.sentences(text, min_words=min_words, version=SEGMENTER_VERSION)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True, help="输出 npz 路径")
    ap.add_argument("--paper_list", default=None)
    ap.add_argument("--tier", choices=["A"], default="A")
    ap.add_argument("--tau", type=float, default=1.0, help="论文内 softmax 温度")
    ap.add_argument("--lam", type=float, default=0.0, help="矛盾项权重（信号 A 固定 0，本档不含 NLI）")
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--k", type=int, default=0, help="检索 top-k（信号 A 取 1，即每句最佳匹配段落）")
    ap.add_argument("--fit_scope", choices=["train", "all"], default="train",
                    help="TF-IDF 的拟合语料：train=只用训练侧论文的段落与训练侧评审的 claim")
    ap.add_argument("--split", choices=["paper", "row"], default="paper")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_claim_words", type=int, default=5)
    ap.add_argument("--segmenter", choices=list(CS.SUPPORTED), default=CS.VERSION_DEFAULT,
                    help="claim 切分器版本：v1=主线（句末标点空白），v2=稳健性对照（另认换行、保护缩写）")
    args = ap.parse_args()
    set_segmenter(args.segmenter)

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    if args.paper_list:
        with open(args.paper_list, encoding="utf-8") as f:
            want = [ln.strip() for ln in f if ln.strip()]
        df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)

    papers = sorted(df.Paper_id.unique().tolist())
    if args.split == "paper":
        tr_p, _, _ = split_papers(papers, args.seed)
        train_papers = set(tr_p)
        train_rows = df.index[df.Paper_id.isin(train_papers)].to_numpy()
    else:
        from sklearn.model_selection import train_test_split
        y_all = df.label.to_numpy().astype(int)
        idx = np.arange(len(df))
        train_rows, temp = train_test_split(idx, test_size=0.30, random_state=args.seed, stratify=y_all)
        train_papers = set(df.loc[train_rows, "Paper_id"])

    # 论文段落：小样本主口径用 title + abstract（章节文本是另一个轴，见小样本实验方案 §4）
    paper_segments = {}
    for pid, txt in df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]].values:
        paper_segments[pid] = sentences(txt, min_words=3)
    seg_list, seg_owner = [], []
    for pid in papers:
        for s in paper_segments[pid]:
            seg_list.append(s)
            seg_owner.append(pid)

    claims, claim_row = [], []
    for i, txt in enumerate(df["review_text"].values):
        for c in sentences(txt, min_words=args.min_claim_words):
            claims.append(c)
            claim_row.append(i)
    claim_row = np.array(claim_row)

    fit_seg = [s for s, pid in zip(seg_list, seg_owner) if args.fit_scope == "all" or pid in train_papers]
    fit_claim = [c for c, r in zip(claims, claim_row) if args.fit_scope == "all" or r in set(train_rows.tolist())]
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

    s = np.zeros(len(df), dtype=np.float64)
    n_claims = np.zeros(len(df), dtype=np.int64)
    for i in range(len(df)):
        cidx = claim_by_row.get(i, [])
        if not cidx:
            continue
        sidx = seg_by_paper[df.Paper_id.iat[i]]
        sim = (X_claim[cidx] @ X_seg[sidx].T).toarray()  # 每条 claim 对所有段落的余弦
        best = sim.max(axis=1)
        s[i] = best.mean()
        n_claims[i] = len(cidx)

    # 论文内相对化：分组划分下整篇论文同侧，取该论文全部评审的 μ/σ，无标签泄漏
    z = np.zeros(len(df), dtype=np.float64)
    z_loo = np.zeros(len(df), dtype=np.float64)
    w = np.ones(len(df), dtype=np.float64)
    single_review_papers = 0
    for pid, gidx in df.groupby("Paper_id").indices.items():
        vals = s[gidx]
        if len(gidx) < 2:
            single_review_papers += 1
            z[gidx] = 0.0
            z_loo[gidx] = 0.0
            w[gidx] = 1.0 / len(gidx)
            continue
        mu, sd = vals.mean(), vals.std(ddof=0)
        z[gidx] = (vals - mu) / (sd + args.eps)
        loo_mu = (vals.sum() - vals) / (len(gidx) - 1)
        loo_sd = np.sqrt(np.maximum(((vals ** 2).sum() - vals ** 2) / (len(gidx) - 1) - loo_mu ** 2, 0.0))
        z_loo[gidx] = (vals - loo_mu) / (loo_sd + args.eps)
        e = np.exp(z[gidx] / args.tau)
        w[gidx] = e / e.sum()

    meta = {
        "script": os.path.basename(__file__),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "tier": args.tier,
        "tier_note": "信号 A（词法档，对应臂 W1）：cos_i 用 TF-IDF 余弦，P_i(支撑)/P_i(矛盾) 两项不参与，检索质量权重 q_i 全 1；输出 s/z 按一致性方向（越高越可信），本子集 s 的 AUC 正类=真 0.5935",
        "tau": args.tau, "lambda": args.lam, "eps": args.eps, "k": args.k,
        "min_claim_words": args.min_claim_words,
        "segmenter": args.segmenter,
        "segmenter_sha256": sha256_file(CS.__file__),
        "paper_text": "title+abstract",
        "fit_scope": args.fit_scope,
        "split": args.split, "seed": args.seed,
        "csv": os.path.abspath(args.csv), "csv_sha256": sha256_file(args.csv),
        "paper_list": os.path.abspath(args.paper_list) if args.paper_list else None,
        "n_papers": len(papers), "n_reviews": int(len(df)), "n_claims": int(len(claims)),
        "n_segments": len(seg_list), "vocab_size": int(len(vec.vocabulary_)),
        "single_review_papers": single_review_papers,
        "s_mean": float(s.mean()), "s_std": float(s.std()),
        "z_mean": float(z.mean()), "z_std": float(z.std()),
        "w_mean": float(w.mean()), "w_std": float(w.std()),
        "n_claims_mean": float(n_claims.mean()),
        "versions": {"python": sys.version.split()[0]},
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, row_id=df["_row_id"].to_numpy().astype(np.int64), s=s.astype(np.float32),
                        z=z.astype(np.float32), z_loo=z_loo.astype(np.float32), w=w.astype(np.float32),
                        meta_json=np.array(json.dumps(meta, ensure_ascii=False)))

    print("写出: {}（{:.1f} KB）".format(os.path.abspath(args.out), os.path.getsize(args.out) / 1e3))
    print("评审 {} 条 / 论文 {} 篇 / claim {} 条 / 段落 {} 条".format(len(df), len(papers), len(claims),
                                                                     len(seg_list)))
    print("s: mean {:.4f} std {:.4f} | z: mean {:.4f} std {:.4f} | w: mean {:.6f} std {:.6f}".format(
        s.mean(), s.std(), z.mean(), z.std(), w.mean(), w.std()))
    print("只有 1 条评审的论文: {} 篇（其 z 记 0）".format(single_review_papers))
    if "label" in df.columns:
        from sklearn.metrics import roc_auc_score
        print("sanity（非闸门 2 口径，仅供核对方向）：s 的 AUC 正类=假 {:.4f}（等价 正类=真 {:.4f}）/ z 的 AUC 正类=假 {:.4f}（等价 正类=真 {:.4f}）".format(
            roc_auc_score(df.label, s), 1 - roc_auc_score(df.label, s),
            roc_auc_score(df.label, z), 1 - roc_auc_score(df.label, z)))


if __name__ == "__main__":
    main()
