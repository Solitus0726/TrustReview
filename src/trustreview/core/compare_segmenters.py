# T1.6 acceptance: boundary overlap rate and downstream AUC difference of the two claim segmenters (spec in claim_segmenter.py).
# Segment A (boundary overlap): for every review in the full corpus, compute the v1 and v2 fragment start sets, match within ±1 character, and report the per-review Jaccard
# Mean/median, exact-match rate, median segment count for both versions, share of reviews containing newlines (v2 detects more newlines).
# Segment B (downstream): Pearson/Spearman for the same columns (default z,gap,halfsim) on the v1 and v2 feature files,
# Max absolute difference, single-column AUC (real first), and a logistic regression probe (same-paper grouped split seed 0, train-side standardization,
# AUROC difference for fit on train, evaluate once on test). The probe is not a graph arm: this only tests the splitter's sensitivity to features,
# Differences in the figure are measured separately by the E group sentence-granularity arm (plan §5.2).
# Usage (server, working dir ~/trustreview/proj):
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
    ap.add_argument("--feat_a", required=True, help='v1 feature npz')
    ap.add_argument("--feat_b", required=True, help='v2 feature npz')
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

    # --- A. Boundary overlap ---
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
    print('== A. Boundary overlap (all %d reviews in the repository, min_words=%d) ==' % (len(reviews), args.min_words))
    for k, v in part_a.items():
        print("  %-42s %s" % (k, ("%.4f" % v) if isinstance(v, float) else v))

    # --- B. Downstream ---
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
    print('== B1. Feature column-by-column consistency and single-column AUC ==')
    print("  %-10s %9s %9s %11s %11s %11s %10s" % ('column', "Pearson", "Spearman", "max|Δ|", "AUC(v1)", "AUC(v2)", "ΔAUC"))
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
    print('== B2. Logistic regression probe (same split, same columns, training-side standardization) ==')
    print('  Train %d rows / test %d rows | AUROC(v1) %.4f | AUROC(v2) %.4f | Δ(v2−v1) %+.4f'
          % (len(tr), len(te), auc_a, auc_b, auc_b - auc_a))

    out = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "script_sha256": sha256_file(os.path.abspath(__file__)),
           "segmenter_sha256": sha256_file(CS.__file__),
           "csv": os.path.abspath(args.csv), "csv_sha256": sha256_file(args.csv),
           "feat_a": os.path.abspath(args.feat_a), "feat_a_sha256": sha256_file(args.feat_a),
           "feat_b": os.path.abspath(args.feat_b), "feat_b_sha256": sha256_file(args.feat_b),
           "boundary": part_a, "downstream": part_b,
           "spec": 'v1 is the main line; v2 is only a robustness control (see claim_segmenter.py)'}
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print('Write out %s' % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
