# T5.4 near-duplicate retrieval control (the "cross-corpus near-duplicate retrieval" row in plan §4.2).
# Spec (copied from the plan):
# * For each review, compute its maximum TF-IDF cosine with all reviews of other papers (`maxcos`) and use that maximum as the score;
# * Also report an 8-gram Jaccard version (`maxjac`);
# * All thresholds are set on the validation set, and the test set is evaluated only once;
# * The plan also requires: the existing feature column `dup8` previously appeared only in the S5 four-column combination, this time it must be reported once as a standalone detector
# -- note that this is within-paper 8-gram repetition, not the same as the cross-paper version above; report both.
# Tokenization is identical to `make_feature_arms.py` / `edge_weight.py` (import and reuse directly to avoid drift).
# Usage (server, working dir ~/trustreview/proj):
#   python near_dup_baseline.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --dataset all_2type_paper --feat data/arm_weights/feat_all.npz \
#       --out ~/trustreview/results/t54_neardup.json --scores_out ~/trustreview/results/t54_neardup_scores.npz

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import normalize

import make_feature_arms as MFA   # Reuse content_words / ngrams / DUP_N to keep the same definition as existing columns.

PAIRS = {"orig_concat": ("original_review", "concatenate"),
         "orig_llmf": ("original_review", "LLM"),
         "llmr_llmf": ("LLM", "LLM")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--feat", default="", help='Existing feature npz (used to report dup8 once as an independent detector)')
    ap.add_argument("--out", required=True)
    ap.add_argument("--scores_out", default="")
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    lab = df["label"].astype(int).to_numpy()
    src = df["source"].astype(str).to_numpy()
    pap = df.Paper_id.to_numpy()
    texts = df["review"].fillna("").astype(str).tolist()
    n = len(df)

    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    row_id = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    assert np.array_equal(row_id, np.arange(len(row_id))), 'The review node indices in the graph are inconsistent with the CSV row numbers'
    side = np.full(len(row_id), "?", dtype=object)
    for nm in ("train", "val", "test"):
        side[g.nodes["review"].data["%s_mask" % nm].numpy().astype(bool)] = nm
    print('row %d; paper %d; side %s' % (n, df.Paper_id.nunique(),
                                     {s: int((side == s).sum()) for s in ("train", "val", "test")}))

    # ---- Version 1: max cross-paper TF-IDF cosine ----
    t0 = time.time()
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
    X = normalize(vec.fit_transform(texts))
    print('TF-IDF matrix %s (vocabulary %d), %.1f seconds' % (X.shape, X.shape[1], time.time() - t0))
    maxcos = np.zeros(n)
    t0 = time.time()
    for s in range(0, n, args.chunk):
        e = min(n, s + args.chunk)
        sim = (X[s:e] @ X.T).toarray()
        sim[pap[s:e, None] == pap[None, :]] = -1.0     # Exclude the same paper (including itself)
        maxcos[s:e] = sim.max(axis=1)
        if (s // args.chunk) % 10 == 0:
            print('  maxcos %d/%d (%.1f seconds)' % (e, n, time.time() - t0), flush=True)
    print('maxcos done, %.1f seconds' % (time.time() - t0))

    # ---- Version 2: max cross-paper 8-gram Jaccard ----
    t0 = time.time()
    grams = [set(" ".join(t) for t in MFA.ngrams(MFA.content_words(x), MFA.DUP_N)) for x in texts]
    index = defaultdict(list)
    for i, gs in enumerate(grams):
        for gm in gs:
            index[gm].append(i)
    print('8-gram: %d reviews, %d grams after deduplication, index built in %.1f seconds'
          % (n, len(index), time.time() - t0))
    maxjac = np.zeros(n)
    t0 = time.time()
    for a in range(n):
        cnt = Counter()
        pa = pap[a]
        for gm in grams[a]:
            for b in index[gm]:
                if pap[b] != pa:
                    cnt[b] += 1
        if cnt:
            la = len(grams[a])
            maxjac[a] = max(c / (la + len(grams[b]) - c) for b, c in cnt.items())
        if a % 2000 == 0:
            print('  maxjac %d/%d (%.1f seconds)' % (a, n, time.time() - t0), flush=True)
    print('maxjac done, %.1f seconds' % (time.time() - t0))

    def val_thr(s):
        m = side == "val"
        cand = np.linspace(float(s[m].min()), float(s[m].max()), 101)
        accs = [accuracy_score(lab[m], (s[m] >= t).astype(int)) for t in cand]
        return float(cand[int(np.argmax(accs))])

    def evaluate(name, s, note=""):
        vthr = val_thr(s)
        mte = side == "test"
        rec = {"val_threshold": round(vthr, 6), "note": note,
               "test_accuracy": round(float(accuracy_score(lab[mte], (s[mte] >= vthr).astype(int))), 6),
               "test_auroc": round(float(roc_auc_score(lab[mte], s[mte])), 6),
               "test_tpr": round(float(((s[mte] >= vthr) & (lab[mte] == 1)).sum() / max(1, (lab[mte] == 1).sum())), 6),
               "test_fpr": round(float(((s[mte] >= vthr) & (lab[mte] == 0)).sum() / max(1, (lab[mte] == 0).sum())), 6),
               "score_mean_fake": round(float(s[mte][lab[mte] == 1].mean()), 6),
               "score_mean_real": round(float(s[mte][lab[mte] == 0].mean()), 6),
               "subsets": {}}
        for k, (a, b) in PAIRS.items():
            m = mte & (src == "LLM") if k == "llmr_llmf" else mte & ((src == a) | (src == b))
            y = (src[m] == b).astype(int)
            if len(np.unique(y)) < 2:
                continue
            rec["subsets"][k] = {"n": int(m.sum()), "positive": b,
                                 "auroc": round(float(roc_auc_score(y, s[m])), 6),
                                 "accuracy_at_val_thr": round(float(accuracy_score(y, (s[m] >= vthr).astype(int))), 6)}
        return rec

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset, "n_rows": n,
           "spec": 'Plan §4.2: maximum cross-paper TF-IDF cosine (also report 8-gram Jaccard); threshold set on the validation set;'
                   'Also report the existing feature column dup8 (within-paper 8-gram repetition) once as an independent detector',
           "tokenizer": 'Reuse make_feature_arms.content_words / ngrams (WORD=[a-z][a-z\\-]{2,} with English stopwords removed, n=8)',
           "tfidf": 'TfidfVectorizer(stop_words=english, sublinear_tf=True, min_df=2) fitted on **all reviews** (cross-corpus retrieval, not training-side fitting)',
           "detectors": {}}

    out["detectors"]["maxcos"] = evaluate("maxcos", maxcos, 'Maximum TF-IDF cosine with all reviews of other papers')
    out["detectors"]["maxjac"] = evaluate("maxjac", maxjac, 'Maximum 8-gram Jaccard with all reviews of other papers')

    # Use the existing feature columns dup8 / dup8_raw as independent detectors
    if args.feat and os.path.exists(args.feat):
        z = np.load(args.feat, allow_pickle=False)
        fid = z["row_id"].astype(np.int64)
        pos = {int(r): i for i, r in enumerate(fid)}
        order = np.array([pos[i] for i in range(n)])
        for col in ("dup8", "dup8_raw"):
            if col in z.files:
                out["detectors"][col] = evaluate(
                    col, z[col].astype(np.float64)[order],
                    'Existing feature columns (**within-paper** 8-gram repetition,' + ('Within-paper z version' if col == "dup8" else 'Raw proportion') + ')')
    else:
        out["detectors"]["dup8"] = {"status": '--feat not provided, cannot evaluate'}

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    if args.scores_out:
        np.savez_compressed(args.scores_out, row_id=row_id, maxcos=maxcos.astype(np.float32),
                            maxjac=maxjac.astype(np.float32), label=lab,
                            mask_val=(side == "val"), mask_test=(side == "test"))
    for k, v in out["detectors"].items():
        if "test_auroc" not in v:
            print("[%s] %s" % (k, v.get("status", "-")))
            continue
        print('[%-10s] val threshold %.4f | test Acc %.4f AUROC %.4f TPR %.4f FPR %.4f'
              % (k, v["val_threshold"], v["test_accuracy"], v["test_auroc"], v["test_tpr"], v["test_fpr"]))
        for sk, sv in v["subsets"].items():
            print("             %-12s n=%-5d AUROC %.4f" % (sk, sv["n"], sv["auroc"]))
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
