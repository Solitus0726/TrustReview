# 两个特征 npz 的逐列对照（T1.2 的 IDF 拟合范围对照、以及任何两版特征文件的差异量化）。
# 报：逐列 Pearson/Spearman、最大与平均绝对差、单列 AUC(真在前) 及其差值；可选把差异最大的列名列出来。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python compare_feat_npz.py --a data/arm_weights/feat_all.npz \
#       --b data/arm_weights/feat_all_idftrain.npz --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --only ground,spec_idf,spec_rare,spec_ovp --out ../results/t12_idf_scope.json

import argparse
import hashlib
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score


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
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--csv", default="", help="给了就算单列 AUC（真在前）")
    ap.add_argument("--only", default="", help="只比这些列（逗号分隔）；默认比两边共有的全部列")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    A = np.load(args.a, allow_pickle=False)
    B = np.load(args.b, allow_pickle=False)
    rid_a, rid_b = A["row_id"].astype(np.int64), B["row_id"].astype(np.int64)
    if np.array_equal(rid_a, rid_b):
        idx = np.arange(len(rid_a))
    else:
        order = {int(r): i for i, r in enumerate(rid_b)}
        idx = np.array([order[int(r)] for r in rid_a])

    keys = [k for k in A.keys() if k not in ("row_id", "meta_json") and k in B.keys()]
    if args.only:
        want = [c.strip() for c in args.only.split(",") if c.strip()]
        keys = [k for k in keys if k in want]
    lab = None
    if args.csv:
        lab = pd.read_csv(args.csv)["label"].to_numpy().astype(int)
        assert len(lab) == len(rid_a), "CSV 行数与 npz 不一致"

    out = {}
    print("%-16s %9s %9s %11s %11s %11s %10s" % ("列", "Pearson", "Spearman", "max|Δ|", "mean|Δ|", "AUC(a)", "ΔAUC"))
    for k in sorted(keys):
        a = A[k].astype(np.float64)
        b = B[k].astype(np.float64)[idx]
        if a.std() == 0 and b.std() == 0:
            pear = spear = 1.0
        else:
            pear = float(pearsonr(a, b)[0]) if a.std() > 0 and b.std() > 0 else float("nan")
            spear = float(spearmanr(a, b)[0]) if a.std() > 0 and b.std() > 0 else float("nan")
        rec = {"pearson": pear, "spearman": spear,
               "max_abs_diff": float(np.max(np.abs(a - b))),
               "mean_abs_diff": float(np.mean(np.abs(a - b)))}
        if lab is not None:
            rec["auc_true_first_a"] = float(roc_auc_score(1 - lab, a))
            rec["auc_true_first_b"] = float(roc_auc_score(1 - lab, b))
            rec["auc_diff_b_minus_a"] = rec["auc_true_first_b"] - rec["auc_true_first_a"]
        out[k] = rec
        print("%-16s %9.4f %9.4f %11.5f %11.5f %11.4f %+10.5f"
              % (k, rec["pearson"], rec["spearman"], rec["max_abs_diff"], rec["mean_abs_diff"],
                 rec.get("auc_true_first_a", float("nan")), rec.get("auc_diff_b_minus_a", float("nan"))))

    if lab is not None:
        diffs = sorted(out.items(), key=lambda kv: -abs(kv[1]["auc_diff_b_minus_a"]))
        print("AUC 差最大的三列：%s" % ", ".join("%s(%+.4f)" % (k, v["auc_diff_b_minus_a"]) for k, v in diffs[:3]))

    payload = {"created_at": datetime.now().isoformat(timespec="seconds"),
               "a": os.path.abspath(args.a), "a_sha256": sha256_file(args.a),
               "b": os.path.abspath(args.b), "b_sha256": sha256_file(args.b),
               "csv": os.path.abspath(args.csv) if args.csv else None,
               "per_column": out}
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(payload, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("写出 %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
