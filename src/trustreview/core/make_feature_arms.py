# Tier 1 explicit features: compute all feature columns and export npz for injection on the graph (--edge_feature_cols selects columns).
# Protocol matches edge_weight.py exactly: paper side title+abstract, claim=review sentences min_words=5 (pass 1 for the sentence-granularity version),
# TF-IDF(stop_words=english, sublinear_tf=True, min_df=2) is fit on the training side only, paper-level split seed 0.
#
# Columns (for main and ablation; columns with the raw suffix are not standardized within paper, for the C-group T1-raw arm):
# z within-paper z of lexical consistency score s (reuse lex_npz's z directly to stay bit-identical to the lexical setting)
# s_raw raw lexical consistency score s (not standardized)
# gap difference between the mean best-match cosine of the first half and the second half with the paper (raw: gap_raw)
# gap_q1/gap_q3 same quantity with the split points changed to 1/3 and 2/3
# gap_med/gap_min same quantity with the two-half aggregation changed to median / minimum (raw: gap_med_raw / gap_min_raw)
# halfsim TF-IDF cosine of the two half mean vectors (raw: halfsim_raw), plus _q1/_q3 variants
# halfsim_med/halfsim_min median / minimum of the pairwise cosines between the two halves' claims (a single cosine has no aggregation to replace,
# Therefore these three columns are the version after "changing the similarity between the two halves to claim-level aggregation")
# oddgap difference between the mean best-match cosine with the paper of the odd-sentence group and the even-sentence group (raw: oddgap_raw)
# spread mean pairwise cosine among the claims within this review (order-independent; raw: spread_raw)
# lenz within-paper z of the log review word count (raw: lenz_raw)
# p10/lowfrac/gap* and the other S1/S3/S4/S5 group columns (not in the main case, for the body sentence "we also tried other explicit features")
#
# Metadata includes: script and input SHA256, fitting range, per-column mean/std/extremes/single-column AUC (real first), degenerate-case counts.
# Usage (server, working dir ~/trustreview/proj):
#   python make_feature_arms.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list data/all_papers.txt --lex_npz data/arm_weights/scores_all_tau1.npz \
#       --out data/arm_weights/feat_all.npz
# # Sentence-granularity version (used by group E): --min_claim_words 1 --lex_npz data/arm_weights/scores_all_sent1.npz \
# # --out data/arm_weights/feat_all_sent.npz
# # IDF fit scope control: --idf_scope train_only --out data/arm_weights/feat_all_idftrain.npz

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import roc_auc_score

import edge_weight as EW
import claim_segmenter as CS

TAU_LOW = 0.05          # Pre-registered: threshold for low-match claims (TF-IDF cosine scale)
RARE_DF = 5             # Pre-registered: df upper bound for low-frequency technical terms
DUP_N = 8               # Pre-registered: n-gram length for within-paper duplicate detection
WORD = re.compile(r"[a-z][a-z\-]{2,}")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def content_words(text):
    toks = WORD.findall(str(text).lower())
    return [t for t in toks if t not in ENGLISH_STOP_WORDS]


def z_within_paper(vals, groups, eps=1e-6):
    # groups: list of row indices for paper groups (reviews of the same paper; if there is only 1, that paper's z is recorded as 0)
    z = np.zeros(len(vals), dtype=np.float64)
    for g in groups:
        v = vals[g]
        if len(g) < 2:
            continue
        sd = v.std(ddof=0)
        z[g] = (v - v.mean()) / (sd + eps) if sd > 0 else 0.0
    return z


def ngrams(tokens, n):
    return set(tuple(tokens[i:i + n]) for i in range(max(len(tokens) - n + 1, 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", default=None, help='Paper id list; if not given, use the full database')
    ap.add_argument("--lex_npz", required=True, help='Lexical-tier npz (provides authoritative z and s values; granularity must match --min_claim_words)')
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_claim_words", type=int, default=5,
                    help='claim definition: fragments kept after splitting the review into sentences that have at least this many words; 1 = sentence granularity (no filtering of short sentences)')
    ap.add_argument("--idf_scope", choices=["paper_all", "train_only"], default="paper_all",
                    help='Whether the df/IDF of the paper-side corpus uses all papers in the database or only training-side papers (the latter is a control, checking whether corpus statistics constitute a lever)')
    ap.add_argument("--skip_s_groups", action="store_true", help='Only compute the main case and internal consistency columns (used by the sentence-level version)')
    ap.add_argument("--segmenter", choices=list(CS.SUPPORTED), default=CS.VERSION_DEFAULT,
                    help='claim segmenter version (spec in claim_segmenter.py): v1=main line, v2=robustness control')
    args = ap.parse_args()
    EW.set_segmenter(args.segmenter)

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    if args.paper_list:
        want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
        df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)
    papers = sorted(df.Paper_id.unique().tolist())

    tr_p, _, _ = EW.split_papers(papers, args.seed)
    train_papers = set(tr_p)
    train_rows = set(df.index[df.Paper_id.isin(train_papers)].tolist())

    # Paper paragraphs and claims: same line-by-line definition as edge_weight.py
    paper_segments = {}
    for pid, txt in df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]].values:
        paper_segments[pid] = EW.sentences(txt, min_words=3)
    seg_list, seg_owner = [], []
    for pid in papers:
        for s in paper_segments[pid]:
            seg_list.append(s)
            seg_owner.append(pid)
    claims, claim_row = [], []
    for i, txt in enumerate(df["review_text"].values):
        for c in EW.sentences(txt, min_words=args.min_claim_words):
            claims.append(c)
            claim_row.append(i)
    claim_row = np.array(claim_row)

    fit_seg = [s for s, pid in zip(seg_list, seg_owner) if pid in train_papers]
    fit_claim = [c for c, r in zip(claims, claim_row) if r in train_rows]
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
    vec.fit(fit_seg + fit_claim)
    X_seg = vec.transform(seg_list)
    X_claim = vec.transform(claims)

    seg_by_paper = defaultdict(list)
    for j, pid in enumerate(seg_owner):
        seg_by_paper[pid].append(j)
    claim_by_row = defaultdict(list)
    for j, r in enumerate(claim_row):
        claim_by_row[r].append(j)

    n = len(df)
    s_mean = np.zeros(n)
    p10 = np.zeros(n)
    lowfrac = np.zeros(n)
    gap = np.zeros(n)
    halfsim = np.zeros(n)
    gap_q1 = np.zeros(n)      # Cut point 1/3 (robustness control)
    halfsim_q1 = np.zeros(n)
    gap_q3 = np.zeros(n)      # Cut point 2/3 (robustness control)
    halfsim_q3 = np.zeros(n)
    gap_med = np.zeros(n)     # Aggregation of the two halves: median
    gap_min = np.zeros(n)     # Aggregation of the two halves: minimum
    halfsim_med = np.zeros(n)  # Median of pairwise cosines between the two halves' claims
    halfsim_min = np.zeros(n)  # Minimum of pairwise cosines between the two halves' claims
    oddgap = np.zeros(n)
    spread = np.zeros(n)
    n_claims = np.zeros(n, dtype=np.int64)

    def pair_cos_block(A, B):
        # A and B are both sparse matrices (rows already L2-normalized); returns a dense cosine matrix of shape (len(A), len(B))
        return np.asarray((A @ B.T).todense(), dtype=np.float64)

    def halves(cidx, best, frac):
        cut = max(1, min(len(best) - 1, int(round(len(best) * frac))))
        g = best[:cut].mean() - best[cut:].mean()
        v1 = np.asarray(X_claim[cidx[:cut]].mean(axis=0)).ravel()
        v2 = np.asarray(X_claim[cidx[cut:]].mean(axis=0)).ravel()
        d = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        h = float(v1 @ v2 / d) if d > 0 else 0.0
        g_med = float(np.median(best[:cut]) - np.median(best[cut:]))
        g_min = float(best[:cut].min() - best[cut:].min())
        M = pair_cos_block(X_claim[cidx[:cut]], X_claim[cidx[cut:]])
        h_med = float(np.median(M)) if M.size else 0.0
        h_min = float(M.min()) if M.size else 0.0
        return g, h, g_med, g_min, h_med, h_min

    for i in range(n):
        cidx = claim_by_row.get(i, [])
        n_claims[i] = len(cidx)
        if not cidx:
            continue
        sidx = seg_by_paper[df.Paper_id.iat[i]]
        sim = (X_claim[cidx] @ X_seg[sidx].T).toarray()
        best = sim.max(axis=1)
        s_mean[i] = best.mean()
        p10[i] = np.percentile(best, 10)
        lowfrac[i] = float((best < TAU_LOW).mean())
        if len(best) >= 2:
            (gap[i], halfsim[i], gap_med[i], gap_min[i],
             halfsim_med[i], halfsim_min[i]) = halves(cidx, best, 0.5)
            g1, h1, _, _, _, _ = halves(cidx, best, 1.0 / 3.0)
            g3, h3, _, _, _, _ = halves(cidx, best, 2.0 / 3.0)
            gap_q1[i], halfsim_q1[i] = g1, h1
            gap_q3[i], halfsim_q3[i] = g3, h3
            odd, even = cidx[0::2], cidx[1::2]
            if len(odd) and len(even):
                oddgap[i] = float((X_claim[odd] @ X_seg[sidx].T).toarray().max(axis=1).mean()
                                  - (X_claim[even] @ X_seg[sidx].T).toarray().max(axis=1).mean())
        if len(best) >= 2:
            M = pair_cos_block(X_claim[cidx], X_claim[cidx])
            iu = np.triu_indices(len(cidx), k=1)
            spread[i] = float(M[iu].mean())

    # Length column (z-scored log word count within the paper), used to rule out a "length explanation"
    words = np.array([len(str(t).split()) for t in df["review_text"].tolist()], dtype=float)
    logw = np.log1p(words)

    # df/IDF of the paper-side corpus (paper text only, no labels)
    paper_docs = df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]]
    if args.idf_scope == "train_only":
        paper_docs = paper_docs[paper_docs.Paper_id.isin(train_papers)]
    paper_docs = paper_docs["paper_text"].tolist()
    df_count = Counter()
    for doc in paper_docs:
        df_count.update(set(content_words(doc)))
    N = len(paper_docs)

    def idf(t):
        return float(np.log((N + 1.0) / (1.0 + df_count.get(t, 0))))

    # Technical term threshold: the median of the paper-side vocabulary IDF (the corpus is fixed and does not vary with reviews)
    vocab = [t for t, c in df_count.items() if c >= 1]
    idf_med = float(np.median([idf(t) for t in vocab])) if vocab else 0.0

    ground = np.zeros(n)
    spec_idf = np.zeros(n)
    spec_rare = np.zeros(n)
    spec_ovp = np.zeros(n)
    if not args.skip_s_groups:
        for i in range(n):
            ws = content_words(df["review_text"].iat[i])
            if not ws:
                continue
            idfs = np.array([idf(t) for t in ws])
            spec_idf[i] = idfs.mean()
            spec_rare[i] = float(np.mean([df_count.get(t, 0) <= RARE_DF for t in ws]))
            spec_ovp[i] = float(np.mean([df_count.get(t, 0) == 0 for t in ws]))
            abs_words = set(content_words(df["paper_text"].iat[i]))
            tech = [t for t in ws if idf(t) >= idf_med]
            if tech:
                w = np.array([idf(t) for t in tech])
                miss = np.array([t not in abs_words for t in tech], dtype=float)
                ground[i] = float((w * miss).sum() / w.sum())

    # Within-paper rank, whether it is the shortest, and within-paper 8-gram repetition
    rank = np.zeros(n)
    short = np.zeros(n)
    dup8 = np.zeros(n)
    if not args.skip_s_groups:
        toks = [content_words(t) for t in df["review_text"].tolist()]
        for pid, gidx in df.groupby("Paper_id").indices.items():
            vals = s_mean[gidx]
            order = vals.argsort().argsort().astype(float)
            rank[gidx] = order / max(len(gidx) - 1, 1)
            wc = np.array([len(str(df["review_text"].iat[k]).split()) for k in gidx], dtype=float)
            short[gidx] = (wc == wc.min()).astype(float)
            grams = [ngrams(toks[k], DUP_N) for k in gidx]
            for a, k in enumerate(gidx):
                others = set()
                for b, k2 in enumerate(gidx):
                    if b != a:
                        others |= grams[b]
                if grams[a]:
                    dup8[k] = len(grams[a] & others) / float(len(grams[a]))

    lex = np.load(args.lex_npz, allow_pickle=False)
    lex_lookup = {int(r): i for i, r in enumerate(lex["row_id"].astype(np.int64))}
    order = np.array([lex_lookup[int(r)] for r in df["_row_id"].to_numpy()])
    z_lex = lex["z"].astype(np.float64)[order]
    s_lex = lex["s"].astype(np.float64)[order]
    loo = lex["z_loo"].astype(np.float64)[order]

    paper_ids = df.Paper_id.to_numpy()
    groups = list(df.groupby("Paper_id").indices.values())   # Paper groups (row indices of reviews in the same paper), shared by z standardization and degenerate counts
    zcols = {
        "gap": gap, "halfsim": halfsim, "gap_q1": gap_q1, "halfsim_q1": halfsim_q1,
        "gap_q3": gap_q3, "halfsim_q3": halfsim_q3, "gap_med": gap_med, "gap_min": gap_min,
        "halfsim_med": halfsim_med, "halfsim_min": halfsim_min, "oddgap": oddgap, "spread": spread,
        "lenz": logw,
    }
    rawcols = {k: v for k, v in zcols.items()}
    cols = {}
    for k, v in zcols.items():
        cols[k] = z_within_paper(v, groups)
    if not args.skip_s_groups:
        cols.update({
            "p10": z_within_paper(p10, groups),
            "lowfrac": z_within_paper(lowfrac, groups),
            "ground": z_within_paper(ground, groups),
            "spec_idf": z_within_paper(spec_idf, groups),
            "spec_rare": z_within_paper(spec_rare, groups),
            "spec_ovp": z_within_paper(spec_ovp, groups),
            "rank": z_within_paper(rank, groups),
            "short": z_within_paper(short, groups),
            "dup8": z_within_paper(dup8, groups),
        })

    lab = df["label"].to_numpy().astype(int)

    # Degenerate-case count (must not be silently filled with 0)
    single_review_papers = [g for g in groups if len(g) < 2]
    single_rows = int(sum(len(g) for g in single_review_papers))
    degenerate = {
        "n_rows": int(n),
        "rows_with_zero_claims": int((n_claims == 0).sum()),
        "rows_with_one_claim": int((n_claims == 1).sum()),
        "rows_with_lt2_claims": int((n_claims < 2).sum()),
        "papers_with_single_review": int(len(single_review_papers)),
        "rows_in_single_review_papers": single_rows,
        "share_rows_in_single_review_papers": float(single_rows / n) if n else 0.0,
        "note": 'For papers with only 1 review, z is recorded as 0 (following the edge_weight.py convention); for rows with claim<2, gap/halfsim/spread/oddgap are all recorded as 0',
        "claim_count_median": float(np.median(n_claims)),
        "claim_count_p10": float(np.percentile(n_claims, 10)),
        "claim_count_max": int(n_claims.max()),
    }

    stats = {}
    for k, v in sorted(cols.items()):
        stats[k] = {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
                    "max": float(v.max()), "auc_true_first": float(roc_auc_score(1 - lab, v))}
    for k, v in sorted(rawcols.items()):
        stats[k + "_raw"] = {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
                             "max": float(v.max()), "auc_true_first": float(roc_auc_score(1 - lab, v))}

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.basename(os.path.abspath(__file__)),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "reused": {"edge_weight.py": sha256_file(EW.__file__)},
        "csv_sha256": sha256_file(args.csv),
        "paper_list": args.paper_list,
        "paper_list_sha256": sha256_file(args.paper_list) if args.paper_list else None,
        "lex_npz": os.path.abspath(args.lex_npz), "lex_npz_sha256": sha256_file(args.lex_npz),
        "tau_low": TAU_LOW, "rare_df": RARE_DF, "dup_n": DUP_N,
        "min_claim_words": args.min_claim_words,
        "segmenter": args.segmenter,
        "segmenter_sha256": sha256_file(CS.__file__),
        "granularity": "sentence(min_words=1)" if args.min_claim_words == 1 else "claim(min_words=%d)" % args.min_claim_words,
        "idf_scope": args.idf_scope,
        "idf_median_paper_corpus": idf_med, "n_paper_docs": N,
        "n_papers": len(papers), "n_claims": int(len(claims)), "n_segments": len(seg_list),
        "split_seed": args.seed, "train_papers": len(train_papers),
        "columns": ["z", "s_raw", "loo"] + sorted(cols) + sorted(k + "_raw" for k in rawcols),
        "degenerate": degenerate,
        "column_stats": stats,
        "note": ('Paper-side title+abstract; except z/s_raw/loo/*_raw, all are standardized by within-paper z;'
                 'z and s directly reuse the lexical cache to guarantee bitwise consistency; IDF uses only the paper-side corpus (scope=%s)' % args.idf_scope),
        "sanity": {
            "max_abs_diff_s_vs_lex_cache": float(np.max(np.abs(s_mean - s_lex))),
            "auc_s_true_first": float(roc_auc_score(1 - lab, s_mean)),
            "auc_z_true_first": float(roc_auc_score(1 - lab, z_lex)),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {"row_id": df["_row_id"].to_numpy().astype(np.int64),
               "z": z_lex.astype(np.float32), "s_raw": s_lex.astype(np.float32),
               "loo": loo.astype(np.float32),
               "meta_json": np.array(json.dumps(meta, ensure_ascii=False))}
    for k, v in cols.items():
        payload[k] = v.astype(np.float32)
    for k, v in rawcols.items():
        payload[k + "_raw"] = v.astype(np.float32)

    np.savez_compressed(args.out, **payload)

    print('Write out %s (%.1f KB)' % (os.path.abspath(args.out), os.path.getsize(args.out) / 1e3))
    print('row %d | paper %d | claim %d | granularity %s | IDF scope %s (paper documents %d, threshold %.4f)'
          % (n, len(papers), len(claims), meta["granularity"], args.idf_scope, N, idf_med))
    print('Self-check against the lexical cache: max s difference %.2e (should be near 0) | AUC of s (true first) %.4f | AUC of cached z %.4f'
          % (meta["sanity"]["max_abs_diff_s_vs_lex_cache"], meta["sanity"]["auc_s_true_first"],
             meta["sanity"]["auc_z_true_first"]))
    print('Degenerate: rows with claim=0: %d; rows with claim<2: %d; papers with only 1 review: %d (%d rows, %.4f)'
          % (degenerate["rows_with_zero_claims"], degenerate["rows_with_lt2_claims"],
             degenerate["papers_with_single_review"], degenerate["rows_in_single_review_papers"],
             degenerate["share_rows_in_single_review_papers"]))
    print("%-16s %8s %8s %8s %10s" % ('column', 'Mean', 'Standard deviation', 'Extreme value range', 'AUC (real first)'))
    for k in sorted(cols):
        st = stats[k]
        print("%-16s %+8.4f %8.4f %8.4f %10.4f"
              % (k, st["mean"], st["std"], max(abs(st["min"]), abs(st["max"])), st["auc_true_first"]))
    print("%-16s %+8.4f %8.4f %8.4f %10.4f" % ("s_raw", s_mean.mean(), s_mean.std(),
                                               max(abs(s_mean.min()), abs(s_mean.max())),
                                               roc_auc_score(1 - lab, s_mean)))


if __name__ == "__main__":
    main()
