# 生成三种补充臂的 npz：
#   W1s/W4s/W12s：尺度对齐版边权（把论文内 softmax 权重乘以该论文的评审数，使每篇权重和约等于评审数，
#                 与 W0 的全 1 权重同尺度；分数本身与 z 不变）
#   W13_combo ：三个有信息的分数（词法、稠密、长度）的论文内 z 取等权平均，作为"多分数合并"候选
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python make_extra_arms.py --csv data/rebu_reviews/dataset0416_rebuttal.csv --paper_list .../small400-sample.txt --out_dir data/arm_weights

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd


def load_arm(path):
    z = np.load(path, allow_pickle=False)
    return z["row_id"].astype(np.int64), z["s"].astype(np.float64), z["z"].astype(np.float64), z["w"].astype(np.float64)


def softmax_per_paper(z, paper_ids, tau=1.0):
    w = np.ones(len(z), dtype=np.float64)
    for pid, idx in pd.Series(np.arange(len(z))).groupby(np.asarray(paper_ids)).indices.items():
        vals = z[idx]
        if len(idx) < 2:
            w[idx] = 1.0 / len(idx)
            continue
        e = np.exp((vals - vals.max()) / tau)
        w[idx] = e / e.sum()
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--arm_dir", default="data/arm_weights")
    ap.add_argument("--out_dir", default="data/arm_weights")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    wanted = [l.strip() for l in open(args.paper_list, encoding="utf-8") if l.strip()]
    sub = df[df.Paper_id.isin(wanted)]
    row_id = sub.index.to_numpy().astype(np.int64)
    paper_ids = sub["Paper_id"].to_numpy()
    counts = pd.Series(paper_ids).value_counts()
    per_row_count = np.array([counts[p] for p in paper_ids], dtype=np.float64)

    print("子集行数 %d，论文 %d 篇，每篇评审数中位 %d" % (len(row_id), len(counts), int(np.median(per_row_count))))

    for name in ("W1_lexical", "W4_fusion", "W12_length"):
        rid, s, z, w = load_arm("%s/%s.npz" % (args.arm_dir, name))
        lookup = {int(r): i for i, r in enumerate(rid)}
        order = np.array([lookup[int(r)] for r in row_id])
        s_o, z_o, w_o = s[order], z[order], w[order]
        w_scaled = w_o * per_row_count
        out = "%s/%ss.npz" % (args.out_dir, name)
        np.savez_compressed(out, row_id=row_id, s=s_o, z=z_o, w=w_scaled,
                            meta_json=json.dumps({"tier": name + "_scale_aligned", "tau": 1.0,
                                                  "note": "论文内 softmax 权重乘以该论文评审数，使每篇权重和约等于评审数（与全 1 权重同尺度）；s/z 与源臂一致"},
                                                 ensure_ascii=False))
        print("  写出 %s | w 均值 %.4f（源臂 %.4f）| 每篇权重和均值 %.2f" % (
            out, w_scaled.mean(), w_o.mean(), (w_scaled.sum() / len(counts))))

    parts = []
    for name in ("W1_lexical", "W2_dense", "W12_length"):
        rid, s, z, w = load_arm("%s/%s.npz" % (args.arm_dir, name))
        lookup = {int(r): i for i, r in enumerate(rid)}
        order = np.array([lookup[int(r)] for r in row_id])
        parts.append(z[order])
    z_combo = np.mean(np.stack(parts, axis=0), axis=0)
    w_combo = softmax_per_paper(z_combo, paper_ids, tau=1.0)
    out = "%s/W13_combo.npz" % args.out_dir
    np.savez_compressed(out, row_id=row_id, s=z_combo, z=z_combo, w=w_combo,
                        meta_json=json.dumps({"tier": "W13_combo", "tau": 1.0,
                                              "note": "词法、稠密、长度三路论文内 z 的等权平均；w 为该合并分的论文内 softmax"},
                                             ensure_ascii=False))
    print("  写出 %s | z 均值 %+.4f | w 均值 %.4f" % (out, z_combo.mean(), w_combo.mean()))


if __name__ == "__main__":
    main()
