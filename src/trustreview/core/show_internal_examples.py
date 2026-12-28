# Ground the two "internal consistency" quantities in specific reviews: give the raw value and the text of both halves, to make the mechanism explainable.
# Usage (server, working dir ~/trustreview/proj):
#   python show_internal_examples.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt --n 4

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import edge_weight as EW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--n", type=int, default=4)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
    df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)
    papers = sorted(df.Paper_id.unique().tolist())
    tr_p, _, _ = EW.split_papers(papers, 0)
    train_papers = set(tr_p)
    train_rows = set(df.index[df.Paper_id.isin(train_papers)].tolist())

    seg_list, seg_owner = [], []
    for pid, txt in df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]].values:
        for s in EW.sentences(txt, min_words=3):
            seg_list.append(s)
            seg_owner.append(pid)
    claims, claim_row, claim_text = [], [], []
    for i, txt in enumerate(df["review_text"].values):
        for c in EW.sentences(txt, min_words=5):
            claims.append(c)
            claim_row.append(i)
            claim_text.append(c)
    claim_row = np.array(claim_row)

    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
    vec.fit([s for s, p in zip(seg_list, seg_owner) if p in train_papers]
            + [c for c, r in zip(claims, claim_row) if r in train_rows])
    X_seg = vec.transform(seg_list)
    X_claim = vec.transform(claims)
    seg_by_paper = defaultdict(list)
    for j, p in enumerate(seg_owner):
        seg_by_paper[p].append(j)
    claim_by_row = defaultdict(list)
    for j, r in enumerate(claim_row):
        claim_by_row[r].append(j)

    rows = []
    for i in range(len(df)):
        cidx = claim_by_row.get(i, [])
        if len(cidx) < 4:
            continue
        best = (X_claim[cidx] @ X_seg[seg_by_paper[df.Paper_id.iat[i]]].T).toarray().max(axis=1)
        cut = max(1, len(cidx) // 2)
        v1 = np.asarray(X_claim[cidx[:cut]].mean(axis=0)).ravel()
        v2 = np.asarray(X_claim[cidx[cut:]].mean(axis=0)).ravel()
        d = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        rows.append({"row": i, "src": str(df["source"].iat[i]), "label": int(df["label"].iat[i]),
                     "words": len(df["review_text"].iat[i].split()),
                     "s": float(best.mean()), "p10": float(np.percentile(best, 10)),
                     "gap": float(best[:cut].mean() - best[cut:].mean()),
                     "halfsim": float(v1 @ v2 / d) if d > 0 else 0.0,
                     "first": " ".join(claim_text[j] for j in cidx[:cut]),
                     "second": " ".join(claim_text[j] for j in cidx[cut:])})
    R = pd.DataFrame(rows)
    print('== Distribution of raw values by source (median) ==')
    print(R.groupby(["src", "label"])[["words", "s", "p10", "gap", "halfsim"]].median().to_string())
    print()
    print('== Bottom %d spliced fakes by halfsim ==' % args.n)
    for _, r in R[R.src == "concatenate"].nsmallest(args.n, "halfsim").iterrows():
        print('  row %-5d word count %-4d s %.3f gap %+.3f halfsim %.3f' % (r.row, r.words, r.s, r.gap, r.halfsim))
        print('     first half: %s' % r["first"][:150].replace("\n", " "))
        print('     second half: %s' % r["second"][:150].replace("\n", " "))
    print()
    print('== Top %d raw real reviews by halfsim ==' % args.n)
    for _, r in R[(R.src == "original_review") & (R.label == 0)].nlargest(args.n, "halfsim").iterrows():
        print('  row %-5d word count %-4d s %.3f gap %+.3f halfsim %.3f' % (r.row, r.words, r.s, r.gap, r.halfsim))
        print('     first half: %s' % r["first"][:150].replace("\n", " "))
        print('     second half: %s' % r["second"][:150].replace("\n", " "))
    print()
    print('== Comparison: halfsim quantiles of spliced fakes vs raw reals ==')
    for name, sub in (('Spliced fake', R[R.src == "concatenate"]), ('Raw real', R[(R.src == "original_review") & (R.label == 0)]),
                      ('LLM fake', R[(R.src == "LLM") & (R.label == 1)]), ('LLM real', R[(R.src == "LLM") & (R.label == 0)])):
        q = sub["halfsim"].quantile([0.1, 0.5, 0.9]).tolist()
        g = sub["gap"].abs().median()
        print('  %-6s n=%-5d halfsim 10%%/50%%/90%% = %.3f / %.3f / %.3f | |gap| median %.3f'
              % (name, len(sub), q[0], q[1], q[2], g))


if __name__ == "__main__":
    main()
