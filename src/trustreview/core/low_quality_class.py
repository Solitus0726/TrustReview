# T1.5 低质量但一致的对照类：定义写死 + 从 ORIG 里筛 + 用 LLM 辅助审计的 200 条锚点修正。
# 用途（方案 §2.5）：只报模型在这个类上的**误伤率**——它质量低但不是假评审，判它假就是误伤。
#
# 定义（先按启发式写死，再用审计锚点校正；定义与规模都要存档）：
#   候选 = ORIG 真评审里同时满足
#     (a) 无具体依据：`n_evidence == 0`（评审里没有数字、没有 table/fig/eq/section/appendix 指代、
#         没有指标名与实验类词、没有 [12] 式引用）；
#     (b) 泛泛而谈或只复述摘要：`words < 150` 或 `abs_overlap >= 0.40`（与 title+abstract 的实词 Jaccard）。
#   锚点校正：拿 `llm_audit.py --task quality` 的 200 条 ORIG 结果当锚点（quality ∈ {generic, summary_only,
#   off_topic} 记为"审计判低质量"），报启发式与锚点的 precision / recall / 一致率，据此决定最终定义。
# 用法（服务器，工作目录 ~/trustreview/proj）：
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
    ap.add_argument("--audit", default="", help="quality 审计结果 JSONL（锚点）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", default="", help="给人工读的抽样清单 CSV")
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
    print("ORIG 真评审 %d 条；启发式判低质量 %d 条（%.2f%%）；核心档（无依据且 <100 词）%d 条（%.2f%%）"
          % (len(R), int(R.low_quality_heuristic.sum()), 100.0 * R.low_quality_heuristic.mean(),
             int(R.low_quality_core.sum()), 100.0 * R.low_quality_core.mean()))

    res = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "csv": os.path.abspath(args.csv),
           "definition": {
               "rule": "n_evidence == 0 AND (words < %d OR abs_overlap >= %.2f)" % (args.words_max, args.overlap_min),
               "n_evidence": "数字 / table|fig|eq|section|appendix|algorithm|theorem 指代 / 指标名与实验类词 / [12] 式引用",
               "abs_overlap": "评审与 title+abstract 的实词 Jaccard",
               "scope": "label==0 且 source==original_review（全库 6,359 条）",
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
        print("锚点核对（%d 条审计真评审，其中判低质量 %d 条）：TP %d / FP %d / FN %d / TN %d | precision %s recall %s"
              % (len(sub), int(sub.anchor_low.sum()), tp, fp, fn, tn,
                 ("%.3f" % prec) if prec is not None else "-", ("%.3f" % rec) if rec is not None else "-"))
        # 审计判低质量但启发式漏掉的（用于写"用锚点修正"的说明）
        miss = sub[(~sub.low_quality_heuristic) & sub.anchor_low]
        res["anchor_missed_examples"] = [
            {"row_id": int(r.row_id), "words": int(r.words), "n_evidence": int(r.n_evidence),
             "abs_overlap": float(r.abs_overlap), "anchor_quality": anchor[int(r.row_id)]}
            for _, r in miss.head(10).iterrows()]

    picked = R[R.low_quality_heuristic]
    res["class_rows"] = sorted(int(x) for x in picked.row_id)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("写出 %s（对照类 %d 条）" % (os.path.abspath(args.out), len(res["class_rows"])))

    if args.samples:
        s = picked.sample(min(10, len(picked)), random_state=0)
        with open(args.samples, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["row_id", "paper_id", "words", "n_evidence", "abs_overlap", "review_head_600"])
            for _, r in s.iterrows():
                w.writerow([int(r.row_id), r.paper_id, int(r.words), int(r.n_evidence), "%.3f" % r.abs_overlap,
                            str(df.loc[int(r.row_id), "review"])[:600].replace("\n", " ")])
        print("抽样清单 %s（10 条，供自查可读性）" % os.path.abspath(args.samples))


if __name__ == "__main__":
    main()
