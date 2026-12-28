# Input for the M7 random control arm (the `rand` column in plan §3.3): permute z from feat_all.npz within the same paper.
# Same rule as W11 in build_arm_weights.py, but here for the full corpus; the output is still an npz of "column name z",
# Therefore M7 runs exactly like M1, only the file pointed to by --edge_feature differs (run_args.json records the path and hash).
# Usage (server, working dir ~/trustreview/proj):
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
        raise SystemExit("feat npz's row_id is not 0..n-1 (does not match the unfiltered full-corpus CSV)")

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
        "column": 'z (permutation within the same paper)',
        "note": 'M7 random control: only z is shuffled, everything else unchanged; within-paper permutation preserves the within-paper distribution and reference frame',
        "sanity": {"corr_with_source": float(np.corrcoef(zz, out)[0, 1]),
                   "n_rows": int(len(out))},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, row_id=rid, z=out.astype(np.float32),
                        meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
    print('Write out %s (%d rows, permuted %d papers) | correlation with source z %.4f'
          % (os.path.abspath(args.out), len(out), n_perm_papers, meta["sanity"]["corr_with_source"]))


if __name__ == "__main__":
    main()
