#!/usr/bin/env python3
import numpy as np
from collections import defaultdict
from pathlib import Path
import sys

from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "core"))
import claim_segmenter as CS


MIN_CLAIM_WORDS = 5
MIN_SEG_WORDS = 3
EPS = 1e-6
COLS = ("z", "gap_q1", "halfsim_q1", "gap_q3", "halfsim_q3")


def sentences(text, min_words):
    return CS.sentences(text, min_words=min_words, version="v1")


def text_fields(df):
    paper_text = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    review_text = df["review"].fillna("").astype(str)
    return paper_text.tolist(), review_text.tolist()


def build_corpus(df):
    paper_text, review_text = text_fields(df)
    papers = sorted(df.Paper_id.astype(str).unique().tolist())
    paper_segments = {}
    for pid, txt in zip(df["Paper_id"].astype(str), paper_text):
        if pid not in paper_segments:
            paper_segments[pid] = sentences(txt, MIN_SEG_WORDS)
    seg_list, seg_owner = [], []
    for pid in papers:
        for s in paper_segments[pid]:
            seg_list.append(s)
            seg_owner.append(pid)
    claims, claim_row = [], []
    for i, txt in enumerate(review_text):
        for c in sentences(txt, MIN_CLAIM_WORDS):
            claims.append(c)
            claim_row.append(i)
    claim_row = np.asarray(claim_row, dtype=np.int64)
    return {
        "papers": papers,
        "paper_segments": paper_segments,
        "seg_list": seg_list,
        "seg_owner": seg_owner,
        "claims": claims,
        "claim_row": claim_row,
        "review_text": review_text,
    }


class FeatureSpace:
    def __init__(self, vectorizer, fit_summary):
        self.vectorizer = vectorizer
        self.fit_summary = fit_summary

    @classmethod
    def fit_original(cls, df, train_indices):
        corpus = build_corpus(df)
        train_papers = set(df.loc[train_indices, "Paper_id"].astype(str).tolist())
        train_rows = set(int(x) for x in train_indices)
        fit_seg = [s for s, pid in zip(corpus["seg_list"], corpus["seg_owner"]) if pid in train_papers]
        fit_claim = [c for c, r in zip(corpus["claims"], corpus["claim_row"]) if int(r) in train_rows]
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
        vec.fit(fit_seg + fit_claim)
        summary = {
            "fit_scope": "original train rows only",
            "n_train_rows": len(train_rows),
            "n_train_papers": len(train_papers),
            "n_fit_paper_segments": len(fit_seg),
            "n_fit_claims": len(fit_claim),
            "vocab_size": int(len(vec.vocabulary_)),
            "vectorizer": "TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2)",
            "claim_min_words": MIN_CLAIM_WORDS,
            "paper_segment_min_words": MIN_SEG_WORDS,
            "segmenter": "v1",
            "z_eps": EPS,
        }
        return cls(vec, summary), corpus

    def compute(self, df, corpus=None):
        if corpus is None:
            corpus = build_corpus(df)
        X_seg = self.vectorizer.transform(corpus["seg_list"])
        X_claim = self.vectorizer.transform(corpus["claims"])
        seg_by_paper = defaultdict(list)
        for j, pid in enumerate(corpus["seg_owner"]):
            seg_by_paper[pid].append(j)
        claim_by_row = defaultdict(list)
        for j, r in enumerate(corpus["claim_row"]):
            claim_by_row[int(r)].append(j)
        n = len(df)
        s_mean = np.zeros(n, dtype=np.float64)
        gap_q1 = np.zeros(n, dtype=np.float64)
        halfsim_q1 = np.zeros(n, dtype=np.float64)
        gap_q3 = np.zeros(n, dtype=np.float64)
        halfsim_q3 = np.zeros(n, dtype=np.float64)
        n_claims = np.zeros(n, dtype=np.int64)

        def halves(cidx, best, frac):
            cut = max(1, min(len(best) - 1, int(round(len(best) * frac))))
            g = best[:cut].mean() - best[cut:].mean()
            v1 = np.asarray(X_claim[cidx[:cut]].mean(axis=0)).ravel()
            v2 = np.asarray(X_claim[cidx[cut:]].mean(axis=0)).ravel()
            d = float(np.linalg.norm(v1) * np.linalg.norm(v2))
            h = float(v1 @ v2 / d) if d > 0 else 0.0
            return float(g), h

        for i in range(n):
            cidx = claim_by_row.get(i, [])
            n_claims[i] = len(cidx)
            if not cidx:
                continue
            sidx = seg_by_paper[df.Paper_id.astype(str).iat[i]]
            sim = (X_claim[cidx] @ X_seg[sidx].T).toarray()
            best = sim.max(axis=1)
            s_mean[i] = best.mean()
            if len(best) >= 2:
                g1, h1 = halves(cidx, best, 1.0 / 3.0)
                g3, h3 = halves(cidx, best, 2.0 / 3.0)
                gap_q1[i], halfsim_q1[i] = g1, h1
                gap_q3[i], halfsim_q3[i] = g3, h3

        groups = [np.asarray(g, dtype=np.int64) for g in df.groupby("Paper_id").indices.values()]
        z = z_within_paper(s_mean, groups, EPS)
        gap_q1 = z_within_paper(gap_q1, groups, EPS)
        halfsim_q1 = z_within_paper(halfsim_q1, groups, EPS)
        gap_q3 = z_within_paper(gap_q3, groups, EPS)
        halfsim_q3 = z_within_paper(halfsim_q3, groups, EPS)
        return {
            "s_mean": s_mean,
            "z": z,
            "gap_q1": gap_q1,
            "halfsim_q1": halfsim_q1,
            "gap_q3": gap_q3,
            "halfsim_q3": halfsim_q3,
            "n_claims": n_claims,
        }


def z_within_paper(vals, groups, eps=1e-6):
    z = np.zeros(len(vals), dtype=np.float64)
    for g in groups:
        v = vals[g]
        if len(g) < 2:
            continue
        sd = v.std(ddof=0)
        z[g] = (v - v.mean()) / (sd + eps) if sd > 0 else 0.0
    return z
