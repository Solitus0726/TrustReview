# T1.5 low-quality but consistent control class: fixed definition + filtered from ORIG + 200 anchor corrections audited with LLM assistance.
# Purpose (plan §2.5): report only the model's false-positive rate on this class. It is low quality but not a fake review, so labeling it fake is a false positive.
#
# Definition (hardcoded heuristically first, then corrected with audit anchors; both definition and scale must be archived):
# Candidates = ORIG real reviews that simultaneously satisfy
# (a) No concrete basis: `n_evidence == 0` (no numbers in the review, no table/fig/eq/section/appendix reference,
# no metric names or experiment-type words, and no [12]-style citations);
# (b) Vague or only restating the abstract: `words < 150` or `abs_overlap >= 0.40` (content-word Jaccard with title+abstract).
# Anchor calibration: use the 200 ORIG results from `llm_audit.py --task quality` as the anchor (quality ∈ {generic, summary_only,
# off_topic} is recorded as "audit judged low quality"), report precision / recall / agreement of the heuristic and the anchor, and decide the final definition from that.
# Usage (server, working dir ~/trustreview/proj):
#   python low_quality_class.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --audit ../results/audit_quality.jsonl --out ../results/t15_low_quality.json \
#       --samples ../results/t15_low_quality_samples.csv

import argparse
import csv
import json
import os
import re
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD = re.compile(r"[a-z][a-z\-]{2,}")
EVIDENCE = re.compile(
    r"\d|\b(?:table|tab|fig|figure|eq|equation|section|sec|appendix|algorithm|theorem|lemma|proof|"
    r"accuracy|f1|bleu|rouge|auc|precision|recall|perplexity|baseline|ablation|hyperparameter|"
    r"dataset|corpus|experiment|metric|benchmark)\b|\[\d+\]", re.I)


def content_words(text):
    return [t for t in WORD.findall(str(text).lower()) if t not in ENGLISH_STOP_WORDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--audit", default="", help='quality audit result JSONL (anchor)')
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", default="", help='Sampling list CSV for human reading')
    ap.add_argument("--words_max", type=int, default=150)
    ap.add_argument("--overlap_min", type=float, default=0.40)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["source"] = df["source"].astype(str)
    df["label"] = df["label"].astype(int)
    orig = df[(df.label == 0) & (df.source == "original_review")].copy()
    orig["_row_id"] = orig.index

    rows = []
    for _, r in orig.iterrows():
        text = str(r["review"])
        abs_text = str(r["title"]) + " " + str(r["abstract"])
        n_ev = len(EVIDENCE.findall(text))
        wc = len(text.split())
        cw, aw = set(content_words(text)), set(content_words(abs_text))
        ov = len(cw & aw) / max(1, len(cw | aw))
        lowq = (n_ev == 0) and (wc < args.words_max or ov >= args.overlap_min)
        core = (n_ev == 0) and (wc < 100)
        rows.append({"row_id": int(r["_row_id"]), "paper_id": r["Paper_id"], "words": wc,
                     "n_evidence": int(n_ev), "abs_overlap": float(ov),
                     "low_quality_heuristic": bool(lowq), "low_quality_core": bool(core)})
    R = pd.DataFrame(rows)
    print('ORIG true reviews %d; heuristic low-quality %d (%.2f%%); core tier (no evidence and <100 words) %d (%.2f%%)'
          % (len(R), int(R.low_quality_heuristic.sum()), 100.0 * R.low_quality_heuristic.mean(),
             int(R.low_quality_core.sum()), 100.0 * R.low_quality_core.mean()))

    res = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "csv": os.path.abspath(args.csv),
           "definition": {
               "rule": "n_evidence == 0 AND (words < %d OR abs_overlap >= %.2f)" % (args.words_max, args.overlap_min),
               "n_evidence": 'Numbers / table|fig|eq|section|appendix|algorithm|theorem references / metric names and experiment-type words / [12]-style citations',
               "abs_overlap": 'Content-word Jaccard between review and title+abstract',
               "scope": 'label==0 and source==original_review (6,359 entries in the full database)',
           },
           "pool": {"orig_rows": int(len(R)),
                    "low_quality_rows": int(R.low_quality_heuristic.sum()),
                    "low_quality_core_rows": int(R.low_quality_core.sum()),
                    "share": float(R.low_quality_heuristic.mean())}}

    paths = [p.strip() for p in (args.audit or "").split(",") if p.strip()]
    paths = [p for p in paths if os.path.exists(p)]
    if paths:
        recs = []
        for path in paths:
            recs += [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        recs = [r for r in recs if r.get("task") == "quality" and r.get("arm") == "real" and not r.get("error")]
        anchor = {int(r["row_id"]): r.get("quality") for r in recs}
        low_labels = {"generic", "summary_only", "off_topic"}
        sub = R[R.row_id.isin(anchor.keys())].copy()
        sub["anchor_low"] = [anchor[i] in low_labels for i in sub.row_id]
        tp = int((sub.low_quality_heuristic & sub.anchor_low).sum())
        fp = int((sub.low_quality_heuristic & ~sub.anchor_low).sum())
        fn = int((~sub.low_quality_heuristic & sub.anchor_low).sum())
        tn = int((~sub.low_quality_heuristic & ~sub.anchor_low).sum())
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        res["anchor_check"] = {
            "audit_file": [os.path.abspath(p) for p in paths], "n_anchor": int(len(sub)),
            "anchor_low_rows": int(sub.anchor_low.sum()),
            "anchor_label_dist": dict(Counter(anchor.values())),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": prec, "recall": rec,
            "agreement": float((tp + tn) / max(1, len(sub))),
        }
        print('Anchor check (%d audited true reviews, of which %d judged low quality): TP %d / FP %d / FN %d / TN %d | precision %s recall %s'
              % (len(sub), int(sub.anchor_low.sum()), tp, fp, fn, tn,
                 ("%.3f" % prec) if prec is not None else "-", ("%.3f" % rec) if rec is not None else "-"))
        # Items the audit judged low quality but the heuristic missed (used to write the "corrected with anchors" explanation)
        miss = sub[(~sub.low_quality_heuristic) & sub.anchor_low]
        res["anchor_missed_examples"] = [
            {"row_id": int(r.row_id), "words": int(r.words), "n_evidence": int(r.n_evidence),
             "abs_overlap": float(r.abs_overlap), "anchor_quality": anchor[int(r.row_id)]}
            for _, r in miss.head(10).iterrows()]

    picked = R[R.low_quality_heuristic]
    res["class_rows"] = sorted(int(x) for x in picked.row_id)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print('Write out %s (control class %d entries)' % (os.path.abspath(args.out), len(res["class_rows"])))

    if args.samples:
        s = picked.sample(min(10, len(picked)), random_state=0)
        with open(args.samples, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["row_id", "paper_id", "words", "n_evidence", "abs_overlap", "review_head_600"])
            for _, r in s.iterrows():
                w.writerow([int(r.row_id), r.paper_id, int(r.words), int(r.n_evidence), "%.3f" % r.abs_overlap,
                            str(df.loc[int(r.row_id), "review"])[:600].replace("\n", " ")])
        print('Sampling list %s (10 items, for self-checking readability)' % os.path.abspath(args.samples))


if __name__ == "__main__":
    main()
