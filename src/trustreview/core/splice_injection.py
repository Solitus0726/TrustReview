# Concatenation injection experiment: construct concatenations ourselves to test whether these quantities capture the operation of "mixing different sources" or the labels of our dataset.
# Four variants (the same pair of real reviews A, B from different papers; all sentences come from A or B, so the sentence-vector cache for gate 2 can be queried directly):
# original A as-is
# shuffle randomly shuffle the sentence order of A (vocabulary, length, and author unchanged; only order is destroyed)
# splice first half of A + second half of B (positional splice)
# interleave interleave the sentences of A and B (non-positional concatenation; positional splitting cannot catch the seam)
# Compute for each variant (all against the abstract paragraph of "this paper A"):
# halfsim cosine of the mean vectors of the first and second halves (positional)
# oddgap difference between the mean best-match cosine with the paper of the odd-sentence group and the even-sentence group (non-positional)
# spread mean pairwise cosine within this review (non-positional; closer to 1 means more homogeneous)
# bestmean mean of each claim's best-match cosine against the paper (the form of the existing lexical score)
# Report the median of each variant and the AUC of "concatenated vs control", running both lexical and semantic sets.
# Usage (server, working dir ~/trustreview/proj):
#   python splice_injection.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt \
#       --cache_dir data/gate2_cache --n_pairs 300

import argparse
import glob
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

import edge_weight as EW

VARIANTS = ("original", "shuffle", "splice", "interleave")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--cache_dir", default="data/gate2_cache")
    ap.add_argument("--n_pairs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_sem", action="store_true",
                    help='Only run the lexical version, do not load sentence vector cache. Purpose: when rechecking archived lexical numbers,'
                         'The cache at hand can run even if its scope is inconsistent with the current paper_list (the cache count must exactly match the rebuild,'
                         'Switching paper_list will cause a mismatch)')
    ap.add_argument("--out", default=None, help='Save the pairwise details as json (for review and archiving)')
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
    df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)
    papers = sorted(df.Paper_id.unique().tolist())

    # Claim/segment order identical to semantic_consistency.py, used for cache alignment
    seg_list, seg_owner = [], []
    for pid, txt in df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]].values:
        for s in EW.sentences(txt, min_words=3):
            seg_list.append(s)
            seg_owner.append(pid)
    claims, claim_row = [], []
    for i, txt in enumerate(df["review_text"].values):
        for c in EW.sentences(txt, min_words=5):
            claims.append(c)
            claim_row.append(i)
    claim_row = np.array(claim_row)

    Cn = Sn = None
    if not args.no_sem:
        E = np.load(sorted(glob.glob(os.path.join(args.cache_dir, "emb_BAAI_bge*.npz")))[0], allow_pickle=False)
        C, S = E["claims"].astype(np.float32), E["segments"].astype(np.float32)
        if C.shape[0] != len(claims) or S.shape[0] != len(seg_list):
            raise SystemExit('Cache and rebuild counts mismatch (%d/%d vs %d/%d)' % (C.shape[0], S.shape[0], len(claims), len(seg_list)))
        Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
        Sn = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    else:
        print('(--no_sem: run only the lexical version, do not load the sentence-vector cache)')
    seg_by_paper = defaultdict(list)
    for j, pid in enumerate(seg_owner):
        seg_by_paper[pid].append(j)
    row_claims = defaultdict(list)
    for j, r in enumerate(claim_row):
        row_claims[int(r)].append(j)

    tvec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
    tvec.fit(claims)

    real = df[(df.label == 0) & (df.source.astype(str) == "original_review")].copy()
    real["n_claim"] = [len(row_claims.get(int(i), [])) for i in real.index]
    pool = real[real.n_claim >= 8]
    print('Usable real reviews for constructing concatenations: %d (at least 8 claims)' % len(pool))

    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(pool))
    half = len(order) // 2
    pairs = []
    for a, b in zip(order[:half], order[half:]):
        ra, rb = pool.iloc[a], pool.iloc[b]
        if ra.Paper_id == rb.Paper_id:
            continue
        pairs.append((int(ra.name), int(rb.name)))
        if len(pairs) >= args.n_pairs:
            break
    print('Construct %d groups (A, B from different papers)' % len(pairs))

    def measures(idx_list, paper_id, use_sem):
        idx = np.array(idx_list)
        if use_sem:
            V, Sx = Cn[idx], Sn[seg_by_paper[paper_id]]
        else:
            X = tvec.transform([claims[j] for j in idx])
            V = np.asarray(X.todense(), dtype=np.float64)
            Sx = np.asarray(tvec.transform([seg_list[j] for j in seg_by_paper[paper_id]]).todense())
            nv = np.linalg.norm(V, axis=1, keepdims=True)
            V = V / np.where(nv == 0, 1, nv)
            ns = np.linalg.norm(Sx, axis=1, keepdims=True)
            Sx = Sx / np.where(ns == 0, 1, ns)
        best = (V @ Sx.T).max(axis=1)
        cut = max(1, len(idx) // 2)
        v1, v2 = V[:cut].mean(axis=0), V[cut:].mean(axis=0)
        d = np.linalg.norm(v1) * np.linalg.norm(v2)
        halfsim = float(v1 @ v2 / d) if d > 0 else 0.0
        odd, even = V[0::2], V[1::2]
        oddgap = float((odd @ Sx.T).max(axis=1).mean() - (even @ Sx.T).max(axis=1).mean()) if len(odd) and len(even) else 0.0
        M = V @ V.T
        iu = np.triu_indices(len(idx), k=1)
        spread = float(M[iu].mean()) if len(idx) >= 3 else 0.0
        return {"halfsim": halfsim, "oddgap": oddgap, "spread": spread, "bestmean": float(best.mean())}

    rows = []
    for ra, rb in pairs:
        ia, ib = row_claims[int(ra)], row_claims[int(rb)]
        pa = df.Paper_id.iat[int(ra)]
        ha, hb = len(ia) // 2, len(ib) // 2
        if ha < 3 or hb < 3:
            continue
        inter = [x for pair in zip(ia[:ha], ib[hb:]) for x in pair]
        variants = {"original": ia, "shuffle": list(rng.permutation(ia)),
                    "splice": ia[:ha] + ib[hb:], "interleave": inter}
        rec = {"pair": "%s|%s" % (ra, rb)}
        for name, idxs in variants.items():
            tags = (("lex", False),) if args.no_sem else (("sem", True), ("lex", False))
            for tag, use_sem in tags:
                m = measures(idxs, pa, use_sem)
                for k, v in m.items():
                    rec["%s_%s_%s" % (tag, name, k)] = v
        # Length (by word count) used to check whether variants are comparable in length
        rec["words_original"] = sum(len(claims[j].split()) for j in ia)
        rec["words_splice"] = sum(len(claims[j].split()) for j in (ia[:ha] + ib[hb:]))
        rec["words_interleave"] = rec["words_splice"]
        rec["words_shuffle"] = rec["words_original"]
        rows.append(rec)
    R = pd.DataFrame(rows)
    print()
    print('== Variant length check (median word count): original %.0f / shuffle %.0f / splice %.0f / interleave %.0f ==' % (
        R.words_original.median(), R.words_shuffle.median(), R.words_splice.median(),
        R.words_interleave.median()))
    print()
    for tag, label in ((("lex", 'Lexical version (TF-IDF)'),) if args.no_sem
                       else (("sem", 'Semantic version (bge)'), ("lex", 'Lexical version (TF-IDF)'))):
        print('== %s medians across variants ==' % label)
        cols = ["%s_%s_%s" % (tag, v, k) for v in VARIANTS for k in ("halfsim", "oddgap", "spread", "bestmean")]
        sub = R[cols].median().to_frame().T
        sub.index = [label]
        print(sub.to_string())
        print('  -- separability (positive class=concatenation) --')
        for m in ("halfsim", "oddgap", "spread", "bestmean"):
            for other in ("original", "shuffle"):
                y = np.r_[np.ones(len(R)), np.zeros(len(R))]
                s = np.r_[R["%s_splice_%s" % (tag, m)].values, R["%s_%s_%s" % (tag, other, m)].values]
                auc_sp = roc_auc_score(y, s)
                s2 = np.r_[R["%s_interleave_%s" % (tag, m)].values, R["%s_%s_%s" % (tag, other, m)].values]
                auc_il = roc_auc_score(y, s2)
                print("     %-9s splice vs %-8s AUC %.4f | interleave vs %-8s AUC %.4f"
                      % (m, other, auc_sp, other, auc_il))
        print()
    if args.out:
        import json as _json
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            _json.dump({"n_pairs": int(len(R)), "seed": args.seed, "paper_list": args.paper_list,
                        "no_sem": bool(args.no_sem),
                        "median_words": {"original": float(R.words_original.median()),
                                         "shuffle": float(R.words_shuffle.median()),
                                         "splice": float(R.words_splice.median()),
                                         "interleave": float(R.words_interleave.median())},
                        "records": R.to_dict(orient="records")}, fh, ensure_ascii=False)
            fh.write("\n")
        print('Pairwise details -> %s (%d groups)' % (args.out, len(R)))


if __name__ == "__main__":
    main()
