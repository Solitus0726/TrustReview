"""Offline consistency scoring and edge weight computation (Signal A: lexical tier, corresponding to arm W1).

As defined in edge_weight_computation_revision_plan.md:

    s(r,p)  = (1/m) · Σ_i [ cos_i · q_i · P_i(support) − λ · P_i(contradiction) ]
    z(r,p)  = ( s(r,p) − μ_p ) / ( σ_p + ε )          # within-paper relativization
    w(r→p)  = exp(z/τ) / Σ_{r'∈p} exp(z(r')/τ)         # within-paper softmax; w(p→r) = 1

Notation aligns with experiment_plan.md §4.3/§4.4: `cos_i` is the cosine between the i-th claim and its best-matching paper paragraph,
`q_i` is the retrieval quality weight (default 1), `P_i(support)`/`P_i(contradiction)` are the NLI entailment/contradiction probabilities.
This script implements **Signal A (lexical tier)**: no NLI, `cos_i` uses TF-IDF cosine, neither `P_i(support)`/`P_i(contradiction)`
term participates, `q_i` is all 1; corresponds to arm W1. Signal B (dense tier, `cos_i` replaced by sentence vectors) corresponds to W2,
exported from cache by build_arm_weights.py, not produced by this script; Signal C (NLI) see experiment_plan.md §4.4.

Direction convention: `s`/`z` in the output are **consistency scores** (higher = more credible). On this subset, lexical cosine and labels are **weakly aligned**
(the credible class actually has slightly higher lexical overlap: s AUC positive=true 0.5935, positive=false 0.4065), but discriminative power is weak,
so this tier can only serve as a "lower-bound baseline" and cannot be used as the main signal; before converting to edge weights, the sign is determined by the direction flag (see experiment_plan.md §4.5).

Output npz (read by build_merged_graph.py and main.py), keys:
    row_id  CSV row number corresponding to the review (for alignment)
    s       raw consistency score
    z       within-paper relativized score
    z_loo   leave-one-out relativized score (exclude self when computing μ/σ)
    w       review→paper edge weight
    meta_json  metadata (tier, τ, λ, ε, k, fitting range, CSV and script hashes, etc.)

Usage (working directory is this directory):
  python edge_weight.py --csv <read-only CSV path> --paper_list ../results/small400-sample.txt       --out data/small400/scores_A.npz --tau 1.0
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import claim_segmenter as CS

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
SEGMENTER_VERSION = CS.VERSION_DEFAULT


def set_segmenter(version):
    # claim segmenter spec in claim_segmenter.py; default v1 (main line), v2 only as a robustness control
    global SEGMENTER_VERSION
    if version not in CS.SUPPORTED:
        raise ValueError('Unknown splitter version: %s' % version)
    SEGMENTER_VERSION = version


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=os.path.dirname(os.path.abspath(__file__)),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def split_papers(paper_ids, seed, ratios=(0.70, 0.15, 0.15)):
    papers = np.array(sorted(paper_ids))
    np.random.RandomState(seed).shuffle(papers)
    n = len(papers)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    return papers[:n_train].tolist(), papers[n_train:n_train + n_val].tolist(), papers[n_train + n_val:].tolist()


def sentences(text, min_words=5):
    return CS.sentences(text, min_words=min_words, version=SEGMENTER_VERSION)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True, help='Output npz path')
    ap.add_argument("--paper_list", default=None)
    ap.add_argument("--tier", choices=["A"], default="A")
    ap.add_argument("--tau", type=float, default=1.0, help='Within-paper softmax temperature')
    ap.add_argument("--lam", type=float, default=0.0, help='contradiction item weight (signal A fixed at 0, this tier excludes NLI)')
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--k", type=int, default=0, help='Retrieve top-k (signal A takes 1, i.e., the best-matching paragraph per sentence)')
    ap.add_argument("--fit_scope", choices=["train", "all"], default="train",
                    help='TF-IDF fitting corpus: train=only paragraphs of training-side papers and claims of training-side reviews')
    ap.add_argument("--split", choices=["paper", "row"], default="paper")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_claim_words", type=int, default=5)
    ap.add_argument("--segmenter", choices=list(CS.SUPPORTED), default=CS.VERSION_DEFAULT,
                    help='claim segmenter version: v1=main line (sentence-ending punctuation + whitespace), v2=robustness control (also recognizes line breaks, protects abbreviations)')
    args = ap.parse_args()
    set_segmenter(args.segmenter)

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    if args.paper_list:
        with open(args.paper_list, encoding="utf-8") as f:
            want = [ln.strip() for ln in f if ln.strip()]
        df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)

    papers = sorted(df.Paper_id.unique().tolist())
    if args.split == "paper":
        tr_p, _, _ = split_papers(papers, args.seed)
        train_papers = set(tr_p)
        train_rows = df.index[df.Paper_id.isin(train_papers)].to_numpy()
    else:
        from sklearn.model_selection import train_test_split
        y_all = df.label.to_numpy().astype(int)
        idx = np.arange(len(df))
        train_rows, temp = train_test_split(idx, test_size=0.30, random_state=args.seed, stratify=y_all)
        train_papers = set(df.loc[train_rows, "Paper_id"])

    # Paper paragraphs: the small-sample main definition uses title + abstract (section text is a separate axis, see small-sample experiment plan §4)
    paper_segments = {}
    for pid, txt in df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]].values:
        paper_segments[pid] = sentences(txt, min_words=3)
    seg_list, seg_owner = [], []
    for pid in papers:
        for s in paper_segments[pid]:
            seg_list.append(s)
            seg_owner.append(pid)

    claims, claim_row = [], []
    for i, txt in enumerate(df["review_text"].values):
        for c in sentences(txt, min_words=args.min_claim_words):
            claims.append(c)
            claim_row.append(i)
    claim_row = np.array(claim_row)

    fit_seg = [s for s, pid in zip(seg_list, seg_owner) if args.fit_scope == "all" or pid in train_papers]
    fit_claim = [c for c, r in zip(claims, claim_row) if args.fit_scope == "all" or r in set(train_rows.tolist())]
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

    s = np.zeros(len(df), dtype=np.float64)
    n_claims = np.zeros(len(df), dtype=np.int64)
    for i in range(len(df)):
        cidx = claim_by_row.get(i, [])
        if not cidx:
            continue
        sidx = seg_by_paper[df.Paper_id.iat[i]]
        sim = (X_claim[cidx] @ X_seg[sidx].T).toarray()  # Cosine of each claim against all paragraphs
        best = sim.max(axis=1)
        s[i] = best.mean()
        n_claims[i] = len(cidx)

    # Within-paper relativization: under grouped splits a whole paper is on one side, so take μ/σ over all reviews of that paper; no label leakage
    z = np.zeros(len(df), dtype=np.float64)
    z_loo = np.zeros(len(df), dtype=np.float64)
    w = np.ones(len(df), dtype=np.float64)
    single_review_papers = 0
    for pid, gidx in df.groupby("Paper_id").indices.items():
        vals = s[gidx]
        if len(gidx) < 2:
            single_review_papers += 1
            z[gidx] = 0.0
            z_loo[gidx] = 0.0
            w[gidx] = 1.0 / len(gidx)
            continue
        mu, sd = vals.mean(), vals.std(ddof=0)
        z[gidx] = (vals - mu) / (sd + args.eps)
        loo_mu = (vals.sum() - vals) / (len(gidx) - 1)
        loo_sd = np.sqrt(np.maximum(((vals ** 2).sum() - vals ** 2) / (len(gidx) - 1) - loo_mu ** 2, 0.0))
        z_loo[gidx] = (vals - loo_mu) / (loo_sd + args.eps)
        e = np.exp(z[gidx] / args.tau)
        w[gidx] = e / e.sum()

    meta = {
        "script": os.path.basename(__file__),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "tier": args.tier,
        "tier_note": 'Signal A (lexical tier, corresponding to arm W1): cos_i uses TF-IDF cosine, the two terms P_i(support)/P_i(contradiction) do not participate, retrieval quality weight q_i is all 1; output s/z follows the consistency direction (higher is more credible), AUC positive class = true for s in this subset 0.5935',
        "tau": args.tau, "lambda": args.lam, "eps": args.eps, "k": args.k,
        "min_claim_words": args.min_claim_words,
        "segmenter": args.segmenter,
        "segmenter_sha256": sha256_file(CS.__file__),
        "paper_text": "title+abstract",
        "fit_scope": args.fit_scope,
        "split": args.split, "seed": args.seed,
        "csv": os.path.abspath(args.csv), "csv_sha256": sha256_file(args.csv),
        "paper_list": os.path.abspath(args.paper_list) if args.paper_list else None,
        "n_papers": len(papers), "n_reviews": int(len(df)), "n_claims": int(len(claims)),
        "n_segments": len(seg_list), "vocab_size": int(len(vec.vocabulary_)),
        "single_review_papers": single_review_papers,
        "s_mean": float(s.mean()), "s_std": float(s.std()),
        "z_mean": float(z.mean()), "z_std": float(z.std()),
        "w_mean": float(w.mean()), "w_std": float(w.std()),
        "n_claims_mean": float(n_claims.mean()),
        "versions": {"python": sys.version.split()[0]},
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, row_id=df["_row_id"].to_numpy().astype(np.int64), s=s.astype(np.float32),
                        z=z.astype(np.float32), z_loo=z_loo.astype(np.float32), w=w.astype(np.float32),
                        meta_json=np.array(json.dumps(meta, ensure_ascii=False)))

    print('Write out: {} ({:.1f} KB)'.format(os.path.abspath(args.out), os.path.getsize(args.out) / 1e3))
    print('Reviews {} / papers {} / claims {} / paragraphs {}'.format(len(df), len(papers), len(claims),
                                                                     len(seg_list)))
    print("s: mean {:.4f} std {:.4f} | z: mean {:.4f} std {:.4f} | w: mean {:.6f} std {:.6f}".format(
        s.mean(), s.std(), z.mean(), z.std(), w.mean(), w.std()))
    print('Papers with only 1 review: {} (their z is recorded as 0)'.format(single_review_papers))
    if "label" in df.columns:
        from sklearn.metrics import roc_auc_score
        print('sanity (non-gate 2 definition, for direction checking only): AUC of s with positive class=false {:.4f} (equivalent positive class=true {:.4f}) / AUC of z with positive class=false {:.4f} (equivalent positive class=true {:.4f})'.format(
            roc_auc_score(df.label, s), 1 - roc_auc_score(df.label, s),
            roc_auc_score(df.label, z), 1 - roc_auc_score(df.label, z)))


if __name__ == "__main__":
    main()
