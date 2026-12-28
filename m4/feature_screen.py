# 档 1 特征的离线筛选：相关性（是否与词法 z 重复）、单独判别力、以及在"词法 z + 长度"上的增量。
# 评估一律按论文分组交叉验证（GroupKFold），避免同篇评审跨折造成乐观偏差。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python feature_screen.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt \
#       --npz data/arm_weights/feat1.npz --out /workspace/trustreview/results/feature-screen.json

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

GROUPS = {
    "F1 证据分布尾部": ["p10", "lowfrac"],
    "F2 内部一致性": ["gap", "halfsim"],
    "F3 IDF 加权接地率": ["ground"],
    "F4 评审特异性": ["spec_idf", "spec_rare", "spec_ovp"],
    "F5 篇内相对": ["loo", "rank", "short", "dup8"],
}


def oof_auc(X, y, groups, folds=5, seed=0):
    # 返回与 result.txt 同口径的 AUC（模型输出 P(假)，按它排序；越高越好，等价于按 P(真) 降序）
    gkf = GroupKFold(n_splits=folds)
    pred = np.zeros(len(y), dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
        clf.fit(sc.transform(X[tr]), y[tr])
        pred[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return float(roc_auc_score(y, pred))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
    df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    words = df["review"].fillna("").astype(str).str.split().str.len().to_numpy(dtype=float)

    z = np.load(args.npz, allow_pickle=False)
    order = {int(r): i for i, r in enumerate(z["row_id"].astype(np.int64))}
    idx = np.array([order[int(r)] for r in df["_row_id"].to_numpy()])
    y = df["label"].to_numpy().astype(int)
    groups = df["Paper_id"].to_numpy()

    def col(name):
        return z[name].astype(np.float64)[idx]

    base = np.column_stack([col("z"), np.log1p(words)])
    auc_base = oof_auc(base, y, groups)
    print("基线（词法 z + log 词数）按论文分组 OOF AUC（result.txt 口径，越高越好）：%.4f" % auc_base)
    print()
    print("%-20s %-28s %8s %8s %8s" % ("特征组", "列", "与z的|ρ|", "单独AUC", "增量ΔAUC"))
    out = {"baseline": {"cols": ["z", "log_words"], "oof_auc": auc_base}, "groups": {}}
    for name, cols in GROUPS.items():
        X = np.column_stack([col(c) for c in cols])
        rho = max(abs(spearmanr(col(c), col("z")).correlation) for c in cols)
        a_alone = oof_auc(X, y, groups)
        Xj = np.column_stack([base, X])
        a_joint = oof_auc(Xj, y, groups)
        print("%-20s %-28s %8.3f %8.4f %+8.4f" % (name, ",".join(cols), rho, a_alone, a_joint - auc_base))
        out["groups"][name] = {"cols": cols, "max_abs_spearman_with_z": float(rho),
                               "oof_auc_alone": a_alone, "oof_auc_with_base": a_joint,
                               "delta_vs_base": float(a_joint - auc_base)}
    print()
    print("单列速览（signed = roc_auc_score(y, col)，>0.5 表示该列在假评审上更高；判别力取 max(signed, 1−signed)）：")
    for c in ["z", "loo", "p10", "lowfrac", "gap", "halfsim", "ground", "spec_idf", "spec_rare",
              "spec_ovp", "rank", "short", "dup8"]:
        v = col(c)
        signed = float(roc_auc_score(y, v))
        print("  %-10s 判别力 %8.4f（signed %+0.3f，%s）| 与 z 的 Spearman %+0.3f"
              % (c, max(signed, 1 - signed), signed,
                 "假更高" if signed > 0.5 else "真更高", spearmanr(v, col("z")).correlation))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")
        print("写出 %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
