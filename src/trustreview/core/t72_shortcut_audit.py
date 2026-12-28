# T7.2 shortcut (corpus fingerprint) audit: find words that appear only in LLM fake reviews and 0 times in other rows, and quantify
# 1 How much the keyword baseline achieves 2 How much M0/M4 remains after removing the rows containing those words.
# Purpose: find out first whether the detector is taking a template shortcut, before a reviewer does.
# Usage: python t72_shortcut_audit.py --saves <saves/MECCH/all_2type_paper> --out <json>

import argparse
import collections
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CSV = os.path.expanduser("~/trustreview/proj/data/rebu_reviews/dataset0416_rebuttal.csv")
M0 = ["2", "4", "6", "9", "8", "10", "11", "12", "13", "14"]     # seed 0..9
M4 = ["15", "16", "17", "18", "19", "21", "20", "24", "22", "27"]  # seed 0..9
TOK = re.compile(r"\b[A-Z][A-Za-z]*[A-Z][A-Za-z]*\b")  # Contains uppercase acronyms (≥2 uppercase letters)


def auroc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saves", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_df", type=int, default=30)
    a = ap.parse_args()

    df = pd.read_csv(CSV)
    is_fake_llm = (df["source"] == "LLM") & (df["label"] == 1)
    txt = df["review"].fillna("").astype(str)

    # Per-row token set
    toks = [set(TOK.findall(t)) for t in txt]
    df_fake = collections.Counter()
    df_other = collections.Counter()
    for i, ts in enumerate(toks):
        tgt = df_fake if is_fake_llm.iat[i] else df_other
        for t in ts:
            tgt[t] += 1
    fps = sorted([t for t, c in df_fake.items() if c >= a.min_df and df_other[t] == 0],
                 key=lambda t: -df_fake[t])
    print('Fingerprint candidates (LLM fake df>=%d and other rows df=0): %d in total' % (a.min_df, len(fps)))
    print('First 30:', [(t, df_fake[t]) for t in fps[:30]])

    hit = np.array([any(f in ts for f in fps) for ts in toks])
    n_fake = int(is_fake_llm.sum())
    print('Coverage of LLM false %d/%d = %.2f%%; other rows hit %d'
          % (int(hit[is_fake_llm.values].sum()), n_fake,
             100 * hit[is_fake_llm.values].mean(), int(hit[~is_fake_llm.values].sum())))

    # Keyword baseline (full set + test subset)
    baseline_all = auroc(df["label"].values, hit.astype(float))

    res = {
        "n_rows": int(len(df)), "n_llm_fake": n_fake,
        "n_fingerprint_tokens": len(fps),
        "fingerprint_tokens": [[t, int(df_fake[t])] for t in fps[:60]],
        "coverage_llm_fake": float(hit[is_fake_llm.values].mean()),
        "fp_other_rows": int(hit[~is_fake_llm.values].sum()),
        "baseline_keyword_auroc_all": baseline_all,
        "arms": {},
    }

    for name, dirs in [("M0", M0), ("M4", M4)]:
        full, clean, base_kw_test = [], [], []
        n_removed = None
        for d in dirs:
            p = os.path.join(a.saves, d, "test_predictions.npz")
            z = np.load(p)
            nid, prob, lab = z["node_id"], z["prob"][:, 1], z["label"]
            assert int((df["label"].values[nid] != lab).sum()) == 0, 'line number mapping mismatch ' + d
            h = hit[nid]
            full.append(auroc(lab, prob))
            clean.append(auroc(lab[~h], prob[~h]))
            base_kw_test.append(auroc(lab, h.astype(float)))
            n_removed = int(h.sum())
        res["arms"][name] = {
            "auroc_full": full, "auroc_clean": clean,
            "auroc_full_mean": float(np.mean(full)), "auroc_clean_mean": float(np.mean(clean)),
            "delta_mean": float(np.mean(clean) - np.mean(full)),
            "n_test_rows_removed": n_removed,
            "baseline_keyword_auroc_test": base_kw_test,
        }
        print('%s full test %.4f±%.4f | after removing fingerprint rows %.4f±%.4f | Δ=%+.4f'
              % (name, np.mean(full), np.std(full, ddof=1), np.mean(clean),
                 np.std(clean, ddof=1), np.mean(clean) - np.mean(full)))

    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print('Write out', a.out)


if __name__ == "__main__":
    main()
