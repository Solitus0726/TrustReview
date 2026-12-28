# T4.6 offline rewrite lower bound (T4.6 in plan §5).
# Apply two types of perturbation to the 300 self-made spliced sets in T4.1 and measure how much the separation of the four consistency quantities decays:
# syn = synonym replacement (corpus-driven distributional neighbors: fit word-level TF-IDF on the claim corpus,
# Use the most cosine-similar non-identical word as a substitute (the server has nltk installed but the WordNet corpus is not downloaded, and external network access may be unavailable)
# rand = random token replacement (replace with words of similar length drawn by frequency from the corpus vocabulary)
# The control group also perturbs original (only to see whether "the perturbation itself" damages separation).
# Must be written as "a lower bound, not a paraphrase test": syn uses vocabulary substitution, does not guarantee semantic equivalence, and does not cover word-order permutation or
# Real model rewrites, so the measured degradation is a lower bound (real rewrites are only harder).
# Usage (server, working dir ~/trustreview/proj):
#   python t46_rewrite.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list ~/trustreview/results/small400-sample.txt \
#       --ratios 0.1,0.3 --out ~/trustreview/results/t46_rewrite.json

import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

import edge_weight as EW

VARIANTS = ("original", "shuffle", "splice", "interleave")
MEASURES = ("halfsim", "oddgap", "spread", "bestmean")
STOP = set("""a an the and or but if while of to in on at by for with without from into over under
is are was were be been being do does did done have has had having this that these those it its as
we our you your they their he she his her not no nor so than then there here which who whom whose
can could may might must shall should will would also such more most other another same very much
many few some any all both each either neither one two three first second new using used use based""".split())
WORD = re.compile(r"[A-Za-z][A-Za-z\-']{2,}")


def build_synonyms(texts, max_features=5000, topk=8):
    # Word-word distributional neighbors: fit word-level TF-IDF on the claim corpus, then compute term-term cosine
    v = TfidfVectorizer(lowercase=True, max_features=max_features, min_df=5, stop_words="english")
    X = v.fit_transform(texts)
    vocab = v.get_feature_names_out()
    S = (X.T @ X).toarray()
    d = np.sqrt(np.clip(np.diag(S), 1e-9, None))
    S = S / np.outer(d, d)
    np.fill_diagonal(S, -1.0)
    out = {}
    for i, w in enumerate(vocab):
        idx = np.argpartition(-S[i], topk)[:topk]
        out[w] = [str(vocab[j]) for j in idx]
    return out, list(vocab)


def perturb(text, mode, ratio, syn, vocab, rng):
    if ratio <= 0 or mode == "none":
        return text
    toks = []
    for m in re.finditer(r"[A-Za-z][A-Za-z\-']*|\S|\s+", text):
        toks.append(m.group(0))
    cand = [i for i, t in enumerate(toks)
            if WORD.fullmatch(t) and t.lower() not in STOP and len(t) >= 4]
    if not cand:
        return text
    k = int(round(ratio * len(cand)))
    pick = rng.choice(len(cand), size=min(k, len(cand)), replace=False)
    for pi in pick:
        i = cand[pi]
        w = toks[i].lower()
        if mode == "syn":
            opts = syn.get(w)
            if opts:
                toks[i] = opts[rng.randint(len(opts))]
        else:
            toks[i] = vocab[rng.randint(len(vocab))]
    return "".join(toks)


def measures(idx_list, paper_id, claims, seg_of_paper, V_all, S_all, tvec):
    idx = np.array(idx_list)
    X = tvec.transform([claims[j] for j in idx])
    V = np.asarray(X.todense(), dtype=np.float64)
    Sx = np.asarray(tvec.transform([claims[j] for j in seg_of_paper]).todense())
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_pairs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ratios", default="0.1,0.3")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
    df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)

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
    seg_of_paper = defaultdict(list)
    for j, pid in enumerate(seg_owner):
        seg_of_paper[pid].append(j)
    row_claims = defaultdict(list)
    for j, r in enumerate(claim_row):
        row_claims[int(r)].append(j)

    # The vectorizer matches the original T4.1: fit on the original claims (perturbation changes only the text, not the reference frame)
    tvec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
    tvec.fit(claims)
    print('Construct synonym table (corpus-driven)...', flush=True)
    syn, vocab = build_synonyms(claims)
    print('  Synonym table %d words; vocabulary %d' % (len(syn), len(vocab)), flush=True)

    real = df[(df.label == 0) & (df.source.astype(str) == "original_review")].copy()
    real["n_claim"] = [len(row_claims.get(int(i), [])) for i in real.index]
    pool = real[real.n_claim >= 8]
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
    print('Construct %d groups (same seed and rules as T4.1)' % len(pairs), flush=True)

    out = {"created_at": pd.Timestamp.now().isoformat(timespec="seconds"),
           "n_pairs": len(pairs), "seed": args.seed,
           "note": 'Lower bound, not a paraphrase test: syn is vocabulary-level distributed nearest-neighbor substitution, does not guarantee semantic equivalence,'
                   'It also does not cover word-order rearrangement and real-model rewriting; real rewriting will only be harder',
           "results": {}}

    for mode in ("none", "syn", "rand", "synB", "randB"):
        ratios = [0.0] if mode == "none" else [float(x) for x in args.ratios.split(",")]
        for ratio in ratios:
            key = "%s@%.2f" % (mode, ratio)
            prng = np.random.RandomState(args.seed + 7)
            # syn/rand: perturb all text (measures whether the comparison survives perturbation)
            # synB/randB: perturb only the half from B in the spliced variant (this is the lower bound for "rewriting fake reviews to evade detection")
            cl_all = ([perturb(c, mode, ratio, syn, vocab, prng) for c in claims]
                      if mode in ("syn", "rand") else None)
            rows = []
            for ra, rb in pairs:
                ia, ib = row_claims[int(ra)], row_claims[int(rb)]
                pa = df.Paper_id.iat[int(ra)]
                ha, hb = len(ia) // 2, len(ib) // 2
                if ha < 3 or hb < 3:
                    continue
                inter = [x for pair in zip(ia[:ha], ib[hb:]) for x in pair]
                variants = {"original": ia, "shuffle": list(np.random.RandomState(args.seed).permutation(ia)),
                            "splice": ia[:ha] + ib[hb:], "interleave": inter}
                bpart = set(ib[hb:])
                rec = {}
                for name, idxs in variants.items():
                    if mode in ("synB", "randB") and name in ("splice", "interleave"):
                        prng2 = np.random.RandomState(args.seed + 7)
                        cl = list(claims)
                        for j in sorted(bpart):
                            cl[j] = perturb(cl[j], mode[:-1], ratio, syn, vocab, prng2)
                    elif cl_all is not None:
                        cl = cl_all
                    else:
                        cl = claims
                    m = measures(idxs, pa, cl, seg_of_paper[pa], None, None, tvec)
                    for k, v in m.items():
                        rec["%s_%s" % (name, k)] = v
                rows.append(rec)
            R = pd.DataFrame(rows)
            res = {}
            for m in MEASURES:
                for other in ("original", "shuffle"):
                    y = np.r_[np.ones(len(R)), np.zeros(len(R))]
                    s = np.r_[R["splice_%s" % m].values, R["%s_%s" % (other, m)].values]
                    res["splice_vs_%s|%s" % (other, m)] = round(float(roc_auc_score(y, s)), 6)
            out["results"][key] = res
            print("[%s] " % key + "  ".join("%s=%.4f" % (k.split("|")[0] + "/" + k.split("|")[1], v)
                                            for k, v in sorted(res.items())), flush=True)

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
