# Offline screening of tier 1 features: correlation (whether it duplicates lexical z), standalone discriminative power, and increment over "lexical z + length".
# All evaluation uses grouped cross-validation by paper (GroupKFold) to avoid optimistic bias from reviews of the same paper spanning folds.
# Usage (server, working dir ~/trustreview/proj):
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
    'F1 evidence distribution tail': ["p10", "lowfrac"],
    'F2 internal consistency': ["gap", "halfsim"],
    'F3 IDF-weighted grounding rate': ["ground"],
    'F4 reviewer specificity': ["spec_idf", "spec_rare", "spec_ovp"],
    'F5 within-paper relative': ["loo", "rank", "short", "dup8"],
}


def oof_auc(X, y, groups, folds=5, seed=0):
    # Return AUC on the same basis as result.txt (model outputs P(fake), sorted by it; higher is better, equivalent to sorting by P(real) descending)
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
    print('Baseline (lexical z + log word count) grouped by paper OOF AUC (result.txt convention, higher is better): %.4f' % auc_base)
    print()
    print("%-20s %-28s %8s %8s %8s" % ('feature group', 'column', '|ρ| with z', 'Standalone AUC', 'Incremental ΔAUC'))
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
    print('Single-column quick view (signed = roc_auc_score(y, col), >0.5 means the column is higher on fake reviews; discriminative power is max(signed, 1−signed)):')
    for c in ["z", "loo", "p10", "lowfrac", "gap", "halfsim", "ground", "spec_idf", "spec_rare",
              "spec_ovp", "rank", "short", "dup8"]:
        v = col(c)
        signed = float(roc_auc_score(y, v))
        print('  %-10s discriminability %8.4f (signed %+0.3f, %s) | Spearman with z %+0.3f'
              % (c, max(signed, 1 - signed), signed,
                 'false higher' if signed > 0.5 else 'true is higher', spearmanr(v, col("z")).correlation))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")
        print('Write out %s' % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
