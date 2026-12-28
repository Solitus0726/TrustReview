# Sensitivity experiment on mixing methods, answering two questions:
# A. Is the concatenation fake in the dataset a whole-block splice (first half from A, second half from B) or interleaved mixing?
# Approach: file_source lists two source papers (of the form "322.json + 329.json"); split the concatenated review into two halves,
# Compute the best-match cosine against the source A and source B abstracts separately, to see whether there is a block structure of "first half matches A, second half matches B".
# Run the same statistics on "two randomly chosen unrelated papers" as a null baseline.
# B. Dose-response for partial forgery: replace a p fraction of the claims in one real review with claims from another paper's review,
# Two replacement methods (whole-block replacement / uniform interleaved replacement), p = 0.1/0.25/0.5, to see at what ratio each of the four quantities starts to fail.
# Usage (server, working dir ~/trustreview/proj):
#   python mix_sensitivity.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt --n_pairs 200

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

import edge_weight as EW


def sentences_min(text, n):
    return EW.sentences(text, min_words=n)


def best_cos(vec, ca, sa):
    # mean of the "best match per row" between the a-group vectors and the b-group vectors
    A = vec.transform(ca)
    B = vec.transform(sa)
    if A.shape[0] == 0 or B.shape[0] == 0:
        return 0.0
    S = (A @ B.T).toarray()
    return float(S.max(axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--cache_dir", default="data/gate2_cache")
    ap.add_argument("--n_pairs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    full = pd.read_csv(args.csv)
    full["Paper_id"] = full.Paper_id.astype(str)
    ab = {}
    for pid, t, a in full.drop_duplicates("Paper_id")[["Paper_id", "title", "abstract"]].values:
        ab[pid] = str(t) + " " + str(a)
    df = full.copy()
    df["_row_id"] = np.arange(len(df))
    want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
    sub = df[df.Paper_id.isin(want)].reset_index(drop=True)

    # --- A. How the fake concatenation is constructed ---
    print('=========== A. In the dataset, is concatenated fake a whole-block concatenation or interleaved mixing ===========')
    concat = sub[(sub.label == 1) & (sub.source.astype(str) == "concatenate")].copy()
    rows = []
    for _, r in concat.iterrows():
        fs = str(r["file_source"])
        ids = re.findall(r"(\d+)\.json", fs)
        if len(ids) != 2:
            continue
        prefix = r["Paper_id"].split("_")[0]
        pa, pb = "%s_%s" % (prefix, ids[0]), "%s_%s" % (prefix, ids[1])
        if pa not in ab or pb not in ab:
            continue
        claims = sentences_min(str(r["review"]), 5)
        if len(claims) < 6:
            continue
        sa, sb = sentences_min(ab[pa], 3), sentences_min(ab[pb], 3)
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1)
        vec.fit(sa + sb + claims)
        cut = len(claims) // 2
        rows.append({"row": int(r["_row_id"]), "host": r["Paper_id"], "src_a": pa, "src_b": pb,
                     "h1_a": best_cos(vec, claims[:cut], sa), "h1_b": best_cos(vec, claims[:cut], sb),
                     "h2_a": best_cos(vec, claims[cut:], sa), "h2_b": best_cos(vec, claims[cut:], sb)})
    R = pd.DataFrame(rows)
    if len(R):
        R["pos_pattern"] = (R.h1_a > R.h1_b) & (R.h2_b > R.h2_a)          # first half matches A, second half matches B
        R["rev_pattern"] = (R.h1_b > R.h1_a) & (R.h2_a > R.h2_b)          # Reverse the whole block
        R["block_any"] = R.pos_pattern | R.rev_pattern
        R["d1"] = R.h1_a - R.h1_b
        R["d2"] = R.h2_a - R.h2_b
        R["asym"] = R.d1 - R.d2
        print("Usable samples: %d (file_source has two sources and both papers' abstracts can be found in the CSV)" % len(R))
        print('  Proportion with A in the first half and B in the second half: %.3f' % R.pos_pattern.mean())
        print('  Proportion of reverse whole-block (B in the first half, A in the second half): %.3f' % R.rev_pattern.mean())
        print('  both combined (whole-block concatenation): %.3f' % R.block_any.mean())
        print('  asymmetry |d1 − d2| median: %.4f; d1 median %.4f, d2 median %.4f' % (
            R.asym.abs().median(), R.d1.median(), R.d2.median()))

    # Null hypothesis: randomly pick two unrelated papers and run the same statistic
    rng = np.random.RandomState(args.seed)
    pids = [p for p in ab if p in set(sub.Paper_id)]
    zero = []
    for _ in range(min(args.n_pairs, len(R) if len(R) else args.n_pairs)):
        pa, pb = rng.choice(pids, 2, replace=False)
        rev = sub[(sub.label == 0) & (sub.source.astype(str) == "original_review")].sample(
            1, random_state=rng.randint(1 << 30)).iloc[0]
        claims = sentences_min(str(rev["review"]), 5)
        if len(claims) < 6:
            continue
        sa, sb = sentences_min(ab[pa], 3), sentences_min(ab[pb], 3)
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1)
        vec.fit(sa + sb + claims)
        cut = len(claims) // 2
        d1 = best_cos(vec, claims[:cut], sa) - best_cos(vec, claims[:cut], sb)
        d2 = best_cos(vec, claims[cut:], sa) - best_cos(vec, claims[cut:], sb)
        zero.append({"d1": d1, "d2": d2, "asym": d1 - d2})
    Z = pd.DataFrame(zero)
    if len(Z):
        print('  Null hypothesis (real reviews + two random papers, n=%d): median asymmetry %.4f' % (len(Z), Z.asym.abs().median()))
        print('  Interpretation: if the median asymmetry of the concatenated fake (%.4f) is clearly above the null hypothesis (%.4f), it indicates a whole-block pattern;' % (
            R.asym.abs().median() if len(R) else float("nan"), Z.asym.abs().median()))
        print('        If the two are close, it indicates that concatenation is at least not a simple structure of the first half being one paper and the second half another.')

    # --- B. Dose-response for partial fabrication ---
    print()
    print('=========== B. Dose-response of partial fabrication (replacing a p proportion of claims with those from other papers) ===========')
    seg_list, seg_owner = [], []
    for pid, t, a in sub.drop_duplicates("Paper_id")[["Paper_id", "title", "abstract"]].values:
        for s in sentences_min(str(t) + " " + str(a), 3):
            seg_list.append(s)
            seg_owner.append(pid)
    claims, claim_row = [], []
    for i, txt in enumerate(sub["review"].fillna("").astype(str).values):
        for c in EW.sentences(txt, min_words=5):
            claims.append(c)
            claim_row.append(i)

    # Lexical space: fit on claims and paper paragraphs together (sensitivity probe only, no train/eval split involved)
    tvec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
    tvec.fit(claims + seg_list)
    Xc = np.asarray(tvec.transform(claims).todense(), dtype=np.float32)
    Xc /= (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)
    Xs_all = np.asarray(tvec.transform(seg_list).todense(), dtype=np.float32)
    Xs_all /= (np.linalg.norm(Xs_all, axis=1, keepdims=True) + 1e-9)
    seg_by_paper = defaultdict(list)
    for j, p in enumerate(seg_owner):
        seg_by_paper[p].append(j)

    real = sub[(sub.label == 0) & (sub.source.astype(str) == "original_review")].copy()
    real["n_claim"] = [len([j for j, r in enumerate(claim_row) if r == i]) for i in real.index]
    pool = real[real.n_claim >= 10]
    print('Usable real reviews: %d (at least 10 claims)' % len(pool))
    order = rng.permutation(len(pool))
    half = len(order) // 2
    pairs = [(int(pool.iloc[a].name), int(pool.iloc[b].name)) for a, b in zip(order[:half], order[half:])
             if pool.iloc[a].Paper_id != pool.iloc[b].Paper_id][:args.n_pairs]

    claim_idx = defaultdict(list)
    for j, r in enumerate(claim_row):
        claim_idx[int(r)].append(j)

    def measures(idx_list, host_paper):
        idx = np.array(idx_list)
        V = Xc[idx]
        Sx = Xs_all[seg_by_paper[host_paper]]
        best = (V @ Sx.T).max(axis=1)
        cut = max(1, len(idx) // 2)
        v1, v2 = V[:cut].mean(axis=0), V[cut:].mean(axis=0)
        halfsim = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
        gap = float(best[:cut].mean() - best[cut:].mean())
        odd, even = V[0::2], V[1::2]
        oddgap = float((odd @ Sx.T).max(axis=1).mean() - (even @ Sx.T).max(axis=1).mean())
        M = V @ V.T
        iu = np.triu_indices(len(idx), k=1)
        spread = float(M[iu].mean())
        return {"halfsim": halfsim, "gap": abs(gap), "oddgap": abs(oddgap), "spread": spread}

    recs = []
    for ia, ib in pairs:
        A_idx = claim_idx[ia]
        B_idx = claim_idx[ib]
        host = sub.Paper_id.iat[ia]
        base = measures(A_idx, host)
        n = len(A_idx)
        for p in (0.1, 0.25, 0.5):
            k = max(1, int(round(n * p)))
            ib_take = list(rng.permutation(B_idx)[:k])
            # Whole-block replacement: overwrite a tail segment with another paper's claim
            block = A_idx[:n - k] + ib_take
            # Uniform interleaved replacement: insert claims from other papers at evenly spaced positions.
            positions = set(np.linspace(0, n - 1, k).astype(int).tolist())
            inter, bi = [], 0
            for i, j in enumerate(A_idx):
                if i in positions and bi < len(ib_take):
                    inter.append(ib_take[bi])
                    bi += 1
                else:
                    inter.append(j)
            for mode, variant in (("block", block), ("interleave", inter)):
                m = measures(variant, host)
                for name in ("halfsim", "gap", "oddgap", "spread"):
                    recs.append({"p": p, "mode": mode, "metric": name,
                                 "base": base[name], "val": m[name]})
    D = pd.DataFrame(recs)
    print()
    print('At each ratio, the separability between replaced and unreplaced values (positive class = replaced; >0.5 indicates the quantity responds to the forged part):')
    print("  %-8s %-11s %s" % ('Proportion', 'Change method', " ".join("%-9s" % m for m in ("halfsim", "gap", "oddgap", "spread"))))
    for p in (0.1, 0.25, 0.5):
        for mode in ("block", "interleave"):
            cells = []
            for name in ("halfsim", "gap", "oddgap", "spread"):
                s = D[(D.p == p) & (D["mode"] == mode) & (D.metric == name)]
                y = np.r_[np.ones(len(s)), np.zeros(len(s))]
                auc = roc_auc_score(y, np.r_[s.val.values, s.base.values])
                cells.append("%-9.3f" % auc)
            print("  %-8.2f %-11s %s" % (p, mode, " ".join(cells)))
    print()
    print('Note: larger halfsim/spread values mean more homogeneous, so if it becomes smaller after replacement, AUC will be below 0.5 (direction is correct);')
    print('      After taking absolute values, a larger gap/oddgap means a larger difference between the two halves (or odd/even sentences); AUC above 0.5 indicates the direction is correct.')


if __name__ == "__main__":
    main()
