# Semantic version of internal consistency: use the sentence vectors cached in gate 2 (bge-base) instead of TF-IDF, and compute the same-family quantities.
# Matches the claim/segment rules in make_feature_arms.py (claim = review sentence, min_words=5; segment = paper sentence, min_words=3),
# Order must also match; the script checks the counts (claim 48447, segment 2529).
# sem_halfsim cosine between the mean vectors of the two halves (positional split)
# sem_gap difference between the two halves' mean "best-match cosine with the paper" (positional split)
# sem_oddgap difference between the mean "best-match cosine with the paper" of the odd-sentence and even-sentence groups (non-positional split)
# sem_spread mean pairwise cosine among the claims within this review (non-positional split; measures whether the whole review is homogeneous)
# Output npz for graph injection (column names are the keys), and print the distribution by source for mechanism checks.
# Usage (server, working dir ~/trustreview/proj):
#   python semantic_consistency.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt \
#       --cache_dir data/gate2_cache --lex_npz data/arm_weights/feat1.npz \
#       --out data/arm_weights/feat_sem.npz

import argparse
import glob
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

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


def z_within_paper(vals, paper_ids, eps=1e-6):
    z = np.zeros(len(vals))
    for pid, g in pd.Series(np.arange(len(vals))).groupby(np.asarray(paper_ids)).indices.items():
        v = vals[g]
        if len(g) < 2:
            continue
        sd = v.std(ddof=0)
        if sd > 0:
            z[g] = (v - v.mean()) / (sd + eps)
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", default=None, help='Paper id list; if not given, use the full database')
    ap.add_argument("--cache_dir", default="data/full_cache")
    ap.add_argument("--lex_npz", default=None, help='Lexical-version feat npz, used to carry out columns such as z together for the combined arm')
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_claim_words", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    if args.paper_list:
        want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
        df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)
    papers = sorted(df.Paper_id.unique().tolist())

    seg_list, seg_owner = [], []
    for pid, txt in df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]].values:
        for s in EW.sentences(txt, min_words=3):
            seg_list.append(s)
            seg_owner.append(pid)
    claims, claim_row = [], []
    for i, txt in enumerate(df["review_text"].values):
        for c in EW.sentences(txt, min_words=args.min_claim_words):
            claims.append(c)
            claim_row.append(i)
    claim_row = np.array(claim_row)

    cand = sorted(glob.glob(os.path.join(args.cache_dir, "emb_BAAI_bge*.npz")))
    if not cand:
        raise SystemExit('No bge sentence vectors in cache')
    emb_path = cand[0]
    E = np.load(emb_path, allow_pickle=False)
    C, S = E["claims"].astype(np.float32), E["segments"].astype(np.float32)
    print('Sentence-vector cache %s: claims %s / segments %s' % (os.path.basename(emb_path), C.shape, S.shape))
    if C.shape[0] != len(claims) or S.shape[0] != len(seg_list):
        raise SystemExit('Cache and rebuild claim/segment counts mismatch (%d/%d vs %d/%d), refusing to continue'
                         % (C.shape[0], S.shape[0], len(claims), len(seg_list)))

    # After normalization, cosine is the dot product
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    Sn = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    seg_by_paper = defaultdict(list)
    for j, pid in enumerate(seg_owner):
        seg_by_paper[pid].append(j)
    claim_by_row = defaultdict(list)
    for j, r in enumerate(claim_row):
        claim_by_row[r].append(j)

    n = len(df)
    sem_halfsim = np.zeros(n)
    sem_gap = np.zeros(n)
    sem_oddgap = np.zeros(n)
    sem_spread = np.zeros(n)
    for i in range(n):
        cidx = claim_by_row.get(i, [])
        if not cidx:
            continue
        Sx = Sn[seg_by_paper[df.Paper_id.iat[i]]]
        best = (Cn[cidx] @ Sx.T).max(axis=1)          # Best match of each claim with this paper
        cut = max(1, len(cidx) // 2)
        if len(cidx) >= 2:
            v1 = Cn[cidx[:cut]].mean(axis=0)
            v2 = Cn[cidx[cut:]].mean(axis=0)
            sem_halfsim[i] = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
            sem_gap[i] = float(best[:cut].mean() - best[cut:].mean())
            odd, even = cidx[0::2], cidx[1::2]
            if len(odd) and len(even):
                sem_oddgap[i] = float((Cn[odd] @ Sx.T).max(axis=1).mean()
                                      - (Cn[even] @ Sx.T).max(axis=1).mean())
        if len(cidx) >= 3:
            M = Cn[cidx] @ Cn[cidx].T
            iu = np.triu_indices(len(cidx), k=1)
            sem_spread[i] = float(M[iu].mean())

    paper_ids = df.Paper_id.to_numpy()
    cols = {
        "sem_halfsim": z_within_paper(sem_halfsim, paper_ids),
        "sem_gap": z_within_paper(sem_gap, paper_ids),
        "sem_oddgap": z_within_paper(sem_oddgap, paper_ids),
        "sem_spread": z_within_paper(sem_spread, paper_ids),
    }
    lab = df["label"].to_numpy().astype(int)

    print()
    print("== Medians of raw values by source (aligned with the lexical version's format for comparison) ==")
    tmp = pd.DataFrame({"src": df["source"].astype(str), "label": lab,
                        "halfsim": sem_halfsim, "gap": sem_gap, "oddgap": sem_oddgap, "spread": sem_spread,
                        "words": df["review_text"].str.split().str.len()})
    print(tmp.groupby(["src", "label"])[["words", "halfsim", "gap", "oddgap", "spread"]].median().to_string())
    print()
    print('== Single-column discriminative power (roc_auc_score(y, col), >0.5 means the column is higher on fake reviews) ==')
    for k, v in cols.items():
        raw = {"sem_halfsim": sem_halfsim, "sem_gap": sem_gap, "sem_oddgap": sem_oddgap,
               "sem_spread": sem_spread}[k]
        s = float(roc_auc_score(lab, raw))
        print('  %-12s discriminability %.4f (signed %+0.3f, %s) | Spearman with word length %+0.3f'
              % (k, max(s, 1 - s), s, 'false higher' if s > 0.5 else 'true is higher',
                 pd.Series(raw).corr(pd.Series(tmp["words"]), method="spearman")))

    payload = {"row_id": df["_row_id"].to_numpy().astype(np.int64)}
    if args.lex_npz:
        L = np.load(args.lex_npz, allow_pickle=False)
        order = {int(r): i for i, r in enumerate(L["row_id"].astype(np.int64))}
        idx = np.array([order[int(r)] for r in df["_row_id"].to_numpy()])
        for k in ("z", "gap", "halfsim", "gap_q1", "halfsim_q1", "gap_q3", "halfsim_q3", "lenz"):
            if k in L:
                payload[k] = L[k][idx]
    for k, v in cols.items():
        payload[k] = v.astype(np.float32)
    # Unstandardized raw quantities: the half-mixed stress set must report both raw and in-paper z versions.
    raws = {"sem_halfsim": sem_halfsim, "sem_gap": sem_gap, "sem_oddgap": sem_oddgap,
            "sem_spread": sem_spread}
    for k, v in raws.items():
        payload[k + "_raw"] = v.astype(np.float32)
    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.basename(os.path.abspath(__file__)),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "emb_cache": os.path.abspath(emb_path), "emb_cache_sha256": sha256_file(emb_path),
        "n_claims": len(claims), "n_segments": len(seg_list), "n_rows": n,
        "min_claim_words": args.min_claim_words,
        "columns": sorted(cols) + sorted(k + "_raw" for k in raws)
                   + (["z", "gap", "halfsim", "lenz"] if args.lex_npz else []),
        "column_stats": {k: {"mean": float(np.mean(v)), "std": float(np.std(v)),
                             "min": float(np.min(v)), "max": float(np.max(v)),
                             "auc_true_first": float(roc_auc_score(1 - lab, v))}
                         for k, v in list(cols.items()) + [(k + "_raw", v) for k, v in raws.items()]},
        "note": 'Semantic-version internal consistency; bge-base sentence vectors, cosine via normalized dot product; z columns standardized within paper, _raw columns are raw quantities',
    }
    payload["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print()
    print('Write out %s (%.1f KB)' % (os.path.abspath(args.out), os.path.getsize(args.out) / 1e3))


if __name__ == "__main__":
    main()
