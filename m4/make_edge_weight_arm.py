# P3/B 组用：把 M4 的五列合成一个标量一致性分，再按 edge_weight 通路做成边权 npz。
# 组合规则（方案 §5.2 B 组的"同一份信息走另一条通路"，组合方式方案未指定，这里写死并记录）：
#   s_M4 = 五列（都已是论文内 z 标准化）的等权平均 → z_M4 = s_M4 的论文内 z → w = 论文内 softmax(z_M4 / tau)
#   只有 1 条评审的论文：z 记 0、w 记 1（与 edge_weight.py 口径一致）
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python make_edge_weight_arm.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --feat data/arm_weights/feat_all.npz --cols z,gap_q1,halfsim_q1,gap_q3,halfsim_q3 \
#       --out data/arm_weights/w_M4.npz --tau 1.0

import argparse
import hashlib
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd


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
    ap.add_argument("--feat", required=True)
    ap.add_argument("--cols", default="z,gap_q1,halfsim_q1,gap_q3,halfsim_q3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=1e-6)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    z = np.load(args.feat, allow_pickle=False)
    cols = [c.strip() for c in args.cols.split(",") if c.strip()]
    missing = [c for c in cols if c not in z]
    if missing:
        raise SystemExit("feat npz 里没有这些列：%s" % missing)
    s = np.mean([z[c].astype(np.float64) for c in cols], axis=0)
    row_id = z["row_id"].astype(np.int64)
    if not np.array_equal(row_id, np.arange(len(df))):
        raise SystemExit("feat npz 的 row_id 不是 0..n-1，与不过滤的全库 CSV 对不上")

    zz = np.zeros(len(s))
    w = np.ones(len(s))
    single = 0
    for pid, gidx in df.groupby("Paper_id").indices.items():
        v = s[gidx]
        if len(gidx) < 2:
            single += 1
            zz[gidx] = 0.0
            w[gidx] = 1.0 / len(gidx)
            continue
        sd = v.std(ddof=0)
        zz[gidx] = (v - v.mean()) / (sd + args.eps) if sd > 0 else 0.0
        e = np.exp(zz[gidx] / args.tau)
        w[gidx] = e / e.sum()

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.basename(os.path.abspath(__file__)),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "source_feat": os.path.abspath(args.feat), "source_feat_sha256": sha256_file(args.feat),
        "csv_sha256": sha256_file(args.csv),
        "cols": cols, "combination": "五列的等权平均（列本身已论文内 z 标准化）",
        "tau": args.tau, "eps": args.eps, "single_review_papers": single,
        "note": "B 组『M4 当边权』与『两路同开』用；z 为 s 的论文内 z，w 为论文内 softmax(z/tau)",
        "sanity": {"s_mean": float(s.mean()), "s_std": float(s.std()),
                   "z_mean": float(zz.mean()), "z_std": float(zz.std()),
                   "w_mean": float(w.mean()), "per_paper_w_sum_mean": float(w.mean() * len(s) / df.Paper_id.nunique())},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, row_id=row_id, s=s.astype(np.float32), z=zz.astype(np.float32),
                        w=w.astype(np.float32), meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
    print("写出 %s | 列 %s | s 均值 %+.4f | z 均值 %+.4f 标准差 %.4f | w 均值 %.6f | 单评审论文 %d 篇"
          % (os.path.abspath(args.out), ",".join(cols), meta["sanity"]["s_mean"],
             meta["sanity"]["z_mean"], meta["sanity"]["z_std"], meta["sanity"]["w_mean"], single))


if __name__ == "__main__":
    main()
