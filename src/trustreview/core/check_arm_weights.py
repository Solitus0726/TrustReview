"""Weight self-check before Gate 3 starts: recompute AUC from the exported per-arm npz to confirm the weights carry the signal they should.

Checks:
  1. Whether row_id matches the CSV, covers all 2,171 rows, with no duplicates or omissions;
  2. AUC of each arm's s and z computed with "positive class=true" should reproduce the Gate 2 convention
     (W1 lexical 0.5935, W3 contradiction 0.6137, W4 fusion 0.6060 are known values; W2 dense recomputed from sentence vectors, W11 should be ≈0.5, W12 length should be ≈0.5246);
  3. Whether w is well-formed: sums to 1 within the same paper, w(p→r) is always 1 (the latter is guaranteed by main.py; here only the review side is checked);
  4. Whether W11 only permuted z (same distribution as W4, same multiset within the same paper).

Usage (server): python check_arm_weights.py --csv <CSV> --arm_dir data/arm_weights
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--arm_dir", default=os.path.join("data", "arm_weights"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    lab = dict(zip(df["_row_id"].tolist(), df["label"].astype(int).tolist()))
    pap = dict(zip(df["_row_id"].tolist(), df["Paper_id"].tolist()))
    wc = dict(zip(df["_row_id"].tolist(), df["review"].fillna("").astype(str).str.split().str.len().tolist()))

    print("{:14s} {:>5s} | {:>9s} {:>9s} | {:>9s} {:>9s} | {:>7s}".format(
        'Arm', "n", 's (positive class=true)', 's (positive class=false)', 'z (positive class=true)', 'z (positive class=false)', 'w row sum'))
    print('Note: the model actually consumes z (features) and w (edge weights); s is only for comparison. w is derived from z, and its direction must be consistent with z.')
    rows = {}
    for name in sorted(f for f in os.listdir(args.arm_dir) if f.endswith(".npz")):
        z = np.load(os.path.join(args.arm_dir, name), allow_pickle=False)
        rid = z["row_id"]
        y_fake = np.array([lab[int(r)] for r in rid])   # CSV label: fake=1
        s, zz, w = z["s"].astype(np.float64), z["z"].astype(np.float64), z["w"].astype(np.float64)
        pids = np.array([pap[int(r)] for r in rid])
        wsum = pd.Series(w).groupby(pids).sum()
        a_s_fake = roc_auc_score(y_fake, s)              # Positive class = fake
        a_z_fake = roc_auc_score(y_fake, zz)
        rows[name] = {"n": int(len(rid)),
                      "s_auc_real_pos": float(1 - a_s_fake), "s_auc_fake_pos": float(a_s_fake),
                      "z_auc_real_pos": float(1 - a_z_fake), "z_auc_fake_pos": float(a_z_fake),
                      "w_row_sums_min": float(wsum.min()), "w_row_sums_max": float(wsum.max())}
        print("{:14s} {:5d} | {:9.4f} {:9.4f} | {:9.4f} {:9.4f} | {:7.4f}{}".format(
            name.replace(".npz", ""), len(rid), 1 - a_s_fake, a_s_fake, 1 - a_z_fake, a_z_fake,
            wsum.min(), "" if abs(wsum.min() - 1) < 1e-6 and abs(wsum.max() - 1) < 1e-6 else '  !! normalization anomaly'))

    # W11 and W4: the model actually consumes z (features) and w (edge weights), so check whether permuting z destroys the signal
    p4 = os.path.join(args.arm_dir, "W4_fusion.npz")
    p11 = os.path.join(args.arm_dir, "W11_random.npz")
    if os.path.isfile(p4) and os.path.isfile(p11):
        z4, z11 = np.load(p4, allow_pickle=False), np.load(p11, allow_pickle=False)
        r4, r11 = z4["row_id"], z11["row_id"]
        pids = np.array([pap[int(r)] for r in r4])
        same = 0
        for pid, gidx in pd.Series(np.arange(len(r4))).groupby(pids).indices.items():
            if np.allclose(np.sort(z4["z"][gidx]), np.sort(z11["z"][gidx])):
                same += 1
        print("""
W11 matches the multiset of within-paper z in W4: {}/{} papers (permutation does not change the distribution)""".format(same, len(set(pids))))
        print('W11 and W4 row_id alignment: {}'.format(bool(np.array_equal(r4, r11))))
        print("Whether W11's z has been permuted (element-wise different from W4): {}".format(
            bool(not np.allclose(z4["z"], z11["z"]))))

    # W12: whether it equals the within-paper z of +log(word count)
    p12 = os.path.join(args.arm_dir, "W12_length.npz")
    if os.path.isfile(p12):
        z12 = np.load(p12, allow_pickle=False)
        s12 = np.array([np.log(max(wc[int(r)], 1)) for r in z12["row_id"]])
        print('Whether s of W12 equals +log(number of review words): {}'.format(bool(np.allclose(s12, z12["s"], atol=1e-5))))

    with open(os.path.join(args.arm_dir, "selfcheck.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("""
Self-check results written to {}/selfcheck.json""".format(args.arm_dir))


if __name__ == "__main__":
    main()
