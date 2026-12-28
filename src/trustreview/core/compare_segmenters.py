# T1.6 验收：两套 claim 切分器的边界重合率与下游 AUC 差（规格见 claim_segmenter.py）。
# A 段（边界重合）：对全库每条评审算 v1 与 v2 的片段起点集合，按 ±1 字符匹配，报逐条 Jaccard 的
#   均值/中位、完全一致的比例、两版的片段数中位、含换行的评审占比（v2 多认换行）。
# B 段（下游）：同一批列（默认 z,gap,halfsim）在 v1 与 v2 特征文件上的 Pearson/Spearman、
#   最大绝对差、单列 AUC(真在前)，以及**逻辑回归探针**（同一论文分组划分 seed 0、训练侧标准化、
#   训练侧拟合、测试侧只评一次）的 AUROC 差。探针不是图上臂：这一条只判切分器对特征的敏感性，
#   图上差异由 E 组句粒度臂另测（方案 §5.2）。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python compare_segmenters.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --feat_a data/arm_weights/feat_all.npz --feat_b data/arm_weights/feat_all_v2seg.npz \
#       --cols z,gap,halfsim --out ../results/t16_segmenter.json

import argparse
import hashlib
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import claim_segmenter as CS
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--feat_a", required=True, help="v1 特征 npz")
    ap.add_argument("--feat_b", required=True, help="v2 特征 npz")
    ap.add_argument("--cols", default="z,gap,halfsim")
    ap.add_argument("--min_words", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cols = [c.strip() for c in args.cols.split(",") if c.strip()]

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    reviews = df["review"].fillna("").astype(str).tolist()
    labels = df["label"].to_numpy().astype(int)

    # ---------- A. 边界重合 ----------
    jac, n1, n2, ident, has_nl = [], [], [], 0, 0
    for t in reviews:
        o1 = CS.piece_offsets(t, "v1")
        o2 = CS.piece_offsets(t, "v2")
        m, j = CS.offset_overlap(o1, o2, tol=1)
        jac.append(j)
        n1.append(len([1 for a, b in o1 if len(t[a:b].split()) >= args.min_words]))
        n2.append(len([1 for a, b in o2 if len(t[a:b].split()) >= args.min_words]))
        if j >= 1.0:
            ident += 1
        if "\n" in t:
            has_nl += 1
    jac = np.array(jac)
    part_a = {
        "n_reviews": len(reviews),
        "boundary_jaccard_mean": float(jac.mean()),
        "boundary_jaccard_median": float(np.median(jac)),
        "boundary_jaccard_p10": float(np.percentile(jac, 10)),
        "share_reviews_identical_boundaries": float(ident / len(reviews)),
        "claims_per_review_median_v1": float(np.median(n1)),
        "claims_per_review_median_v2": float(np.median(n2)),
        "claims_total_v1": int(np.sum(n1)),
        "claims_total_v2": int(np.sum(n2)),
        "share_reviews_with_newline": float(has_nl / len(reviews)),
    }
    print("== A. 边界重合（全库 %d 条评审，min_words=%d）==" % (len(reviews), args.min_words))
    for k, v in part_a.items():
        print("  %-42s %s" % (k, ("%.4f" % v) if isinstance(v, float) else v))

    # ---------- B. 下游 ----------
    A = np.load(args.feat_a, allow_pickle=False)
    B = np.load(args.feat_b, allow_pickle=False)
    rid_a = A["row_id"].astype(np.int64)
    rid_b = B["row_id"].astype(np.int64)
    if not np.array_equal(rid_a, rid_b):
        order = {int(r): i for i, r in enumerate(rid_b)}
        idx = np.array([order[int(r)] for r in rid_a])
    else:
        idx = np.arange(len(rid_a))
    per_col = {}
    for c in cols:
        a = A[c].astype(np.float64)
        b = B[c].astype(np.float64)[idx]
        per_col[c] = {
            "pearson": float(pearsonr(a, b)[0]),
            "spearman": float(spearmanr(a, b)[0]),
            "max_abs_diff": float(np.max(np.abs(a - b))),
            "mean_abs_diff": float(np.mean(np.abs(a - b))),
            "auc_true_first_v1": float(roc_auc_score(1 - labels, a)),
            "auc_true_first_v2": float(roc_auc_score(1 - labels, b)),
        }
        per_col[c]["auc_diff_v2_minus_v1"] = per_col[c]["auc_true_first_v2"] - per_col[c]["auc_true_first_v1"]
    print("== B1. 特征逐列一致性与单列 AUC ==")
    print("  %-10s %9s %9s %11s %11s %11s %10s" % ("列", "Pearson", "Spearman", "max|Δ|", "AUC(v1)", "AUC(v2)", "ΔAUC"))
    for c in cols:
        s = per_col[c]
        print("  %-10s %9.4f %9.4f %11.4f %11.4f %11.4f %+10.4f"
              % (c, s["pearson"], s["spearman"], s["max_abs_diff"], s["auc_true_first_v1"],
                 s["auc_true_first_v2"], s["auc_diff_v2_minus_v1"]))

    papers = sorted(df.Paper_id.unique().tolist())
    tr_p, _, te_p = EW.split_papers(papers, args.seed)
    pid = df.Paper_id.to_numpy()
    tr = np.where(np.isin(pid, tr_p))[0]
    te = np.where(np.isin(pid, te_p))[0]

    def probe(X):
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-9
        Xs = (X - mu) / sd
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(Xs[tr], labels[tr])
        p = clf.predict_proba(Xs[te])[:, 1]
        return float(roc_auc_score(labels[te], p))

    Xa = np.column_stack([A[c].astype(np.float64) for c in cols])
    Xb = np.column_stack([B[c].astype(np.float64)[idx] for c in cols])
    auc_a, auc_b = probe(Xa), probe(Xb)
    part_b = {"cols": cols, "per_column": per_col,
              "probe": {"model": "logistic_regression(max_iter=2000,C=1.0)",
                        "split": "paper-grouped 70/15/15 seed %d" % args.seed,
                        "n_train": int(len(tr)), "n_test": int(len(te)),
                        "auroc_v1": auc_a, "auroc_v2": auc_b, "delta_v2_minus_v1": auc_b - auc_a}}
    print("== B2. 逻辑回归探针（同一划分、同一列、训练侧标准化）==")
    print("  训练 %d 行 / 测试 %d 行 | AUROC(v1) %.4f | AUROC(v2) %.4f | Δ(v2−v1) %+.4f"
          % (len(tr), len(te), auc_a, auc_b, auc_b - auc_a))

    out = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "script_sha256": sha256_file(os.path.abspath(__file__)),
           "segmenter_sha256": sha256_file(CS.__file__),
           "csv": os.path.abspath(args.csv), "csv_sha256": sha256_file(args.csv),
           "feat_a": os.path.abspath(args.feat_a), "feat_a_sha256": sha256_file(args.feat_a),
           "feat_b": os.path.abspath(args.feat_b), "feat_b_sha256": sha256_file(args.feat_b),
           "boundary": part_a, "downstream": part_b,
           "spec": "v1 为主线；v2 只作稳健性对照（见 claim_segmenter.py）"}
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("写出 %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
