# M7 随机对照臂的输入（方案 §3.3 的 `rand` 列）：把 feat_all.npz 的 z 在**同一篇论文内**置换。
# 与 build_arm_weights.py 的 W11 同规则，但这里针对全量语料；输出仍是"列名 z"的 npz，
# 因此 M7 的跑法与 M1 完全一致，只有 --edge_feature 指向的文件不同（run_args.json 会记下路径与哈希）。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python make_rand_arm.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --feat data/arm_weights/feat_all.npz --out data/arm_weights/feat_all_rand.npz --seed 0

import argparse
import hashlib
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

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
    ap.add_argument("--feat", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    z = np.load(args.feat, allow_pickle=False)
    rid, zz = z["row_id"].astype(np.int64), z["z"].astype(np.float64)
    if not np.array_equal(rid, np.arange(len(df))):
        raise SystemExit("feat npz 的 row_id 不是 0..n-1（与不过滤的全库 CSV 对不上）")

    rng = np.random.RandomState(args.seed)
    out = zz.copy()
    n_perm_papers = 0
    for pid, gidx in df.groupby("Paper_id").indices.items():
        if len(gidx) > 1:
            out[gidx] = zz[rng.permutation(gidx)]
            n_perm_papers += 1

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.basename(os.path.abspath(__file__)),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "source_feat": os.path.abspath(args.feat), "source_feat_sha256": sha256_file(args.feat),
        "csv_sha256": sha256_file(args.csv),
        "perm_seed": args.seed, "n_papers_permuted": n_perm_papers,
        "column": "z（同论文内置换）",
        "note": "M7 随机对照：只有 z 被打乱，其余不变；论文内置换保留了篇内分布与参照系",
        "sanity": {"corr_with_source": float(np.corrcoef(zz, out)[0, 1]),
                   "n_rows": int(len(out))},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, row_id=rid, z=out.astype(np.float32),
                        meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
    print("写出 %s（%d 行，置换 %d 篇论文）| 与源 z 的相关系数 %.4f"
          % (os.path.abspath(args.out), len(out), n_perm_papers, meta["sanity"]["corr_with_source"]))


if __name__ == "__main__":
    main()
