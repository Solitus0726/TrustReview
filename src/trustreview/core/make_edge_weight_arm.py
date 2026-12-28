# For P3/B group: combine the five M4 columns into one scalar consistency score, then build an edge-weight npz via the edge_weight path.
# Combination rule (plan §5.2 group B, "the same information through another pathway"; the plan does not specify the combination, so it is hardcoded here and recorded):
# s_M4 = equal-weight average of five columns (all already z-standardized within paper) -> z_M4 = within-paper z of s_M4 -> w = within-paper softmax(z_M4 / tau)
# Papers with only 1 review: z is 0, w is 1 (matches edge_weight.py)
# Usage (server, working dir ~/trustreview/proj):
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
        raise SystemExit('feat npz does not have these columns: %s' % missing)
    s = np.mean([z[c].astype(np.float64) for c in cols], axis=0)
    row_id = z["row_id"].astype(np.int64)
    if not np.array_equal(row_id, np.arange(len(df))):
        raise SystemExit("feat npz's row_id is not 0..n-1, does not match the unfiltered full-database CSV")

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
        "cols": cols, "combination": 'Equal-weight average of the five columns (the columns themselves are already z-standardized within the paper)',
        "tau": args.tau, "eps": args.eps, "single_review_papers": single,
        "note": "Used by Group B's 'M4 as edge weight' and 'both paths on'; z is the within-paper z of s, w is the within-paper softmax(z/tau)",
        "sanity": {"s_mean": float(s.mean()), "s_std": float(s.std()),
                   "z_mean": float(zz.mean()), "z_std": float(zz.std()),
                   "w_mean": float(w.mean()), "per_paper_w_sum_mean": float(w.mean() * len(s) / df.Paper_id.nunique())},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, row_id=row_id, s=s.astype(np.float32), z=zz.astype(np.float32),
                        w=w.astype(np.float32), meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
    print('Write out %s | column %s | s mean %+.4f | z mean %+.4f std %.4f | w mean %.6f | single-reviewer papers %d'
          % (os.path.abspath(args.out), ",".join(cols), meta["sanity"]["s_mean"],
             meta["sanity"]["z_mean"], meta["sanity"]["z_std"], meta["sanity"]["w_mean"], single))


if __name__ == "__main__":
    main()
