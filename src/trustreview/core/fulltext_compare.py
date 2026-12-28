# T1.3 粒度对照的评测：把「全量摘要图」与「全文图」上的同一批 run 摆在一起比。
# 只在有章节文本的行上评（避免 NIPS 行稀释），同时报全量口径作为对照。
# 输入是跑批脚本写出的 run 索引（tag/dataset/arm/seed/dir），输出逐 run 指标与逐 seed 配对差值。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python fulltext_compare.py --index ~/trustreview/results/t13_run_index.tsv \
#       --csv data/rebu_reviews/dataset0416_rebuttal.csv --sections data/sections/sections.jsonl \
#       --out ~/trustreview/results/t13_fulltext.json

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

FT = "all_2type_paper_ft"
ABS = "all_2type_paper"


def load_run(run_dir):
    z = np.load(os.path.join(run_dir, "test_predictions.npz"), allow_pickle=False)
    keys = list(z.keys())
    if "node_id" not in keys:
        raise SystemExit("%s 的 test_predictions.npz 没有 node_id（键 %s）" % (run_dir, keys))
    nid = z["node_id"].astype(np.int64)
    logits = np.asarray(z["logits"], dtype=np.float64)
    prob = np.asarray(z["prob"], dtype=np.float64)
    label = np.asarray(z["label"]).astype(np.int64).ravel()
    pred = logits.argmax(axis=1) if logits.ndim == 2 else (logits > 0).astype(np.int64)
    score = prob[:, 1] if prob.ndim == 2 else prob.ravel()
    return nid, label, pred, score


def metrics(label, pred, score):
    out = {"n": int(len(label)),
           "acc": float((pred == label).mean()),
           "macro_f1": float(f1_score(label, pred, average="macro"))}
    out["auroc"] = float(roc_auc_score(label, score)) if len(set(label.tolist())) > 1 else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--sections", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    sec_papers = set()
    for line in open(args.sections, encoding="utf-8"):
        line = line.strip()
        if line:
            sec_papers.add(str(json.loads(line)["paper_id"]))
    sec_rows = set(df.index[df.Paper_id.isin(sec_papers)].tolist())
    print("有章节文本的论文 %d 篇（其中在全库里的 %d 篇）→ 相关行 %d"
          % (len(sec_papers), df.Paper_id.isin(sec_papers).sum() and len(set(df[df.Paper_id.isin(sec_papers)].Paper_id)),
             len(sec_rows)))

    runs = {}
    with open(args.index, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if not row.get("dir"):
                continue
            ds = (row.get("dataset") or "").strip()
            arm = (row.get("arm") or "").strip()
            seed = int(str(row.get("seed") or "0").strip())
            tag = (row.get("tag") or "%s_%s_s%d" % (ds, arm, seed)).strip()
            if ds and arm and os.path.isdir(row["dir"]):
                runs[(ds, arm, seed)] = (tag, row["dir"].strip())
    print("索引里可用 run：%d 个（%s）" % (len(runs), ", ".join(sorted({k[0] for k in runs}))))

    res = {}
    for (ds, arm, seed), (tag, d) in sorted(runs.items()):
        nid, label, pred, score = load_run(d)
        m_all = metrics(label, pred, score)
        sel = np.array([i in sec_rows for i in nid])
        m_sec = metrics(label[sel], pred[sel], score[sel]) if sel.sum() else None
        res.setdefault((arm, seed), {})[ds] = {"tag": tag, "dir": d, "all": m_all, "section": m_sec}
        print("%-28s %-6s %-3s | 全量 n=%4d Acc %.4f AUROC %s | 章节子集 n=%4d Acc %s AUROC %s"
              % (tag, arm, seed, m_all["n"], m_all["acc"],
                 ("%.4f" % m_all["auroc"]) if m_all["auroc"] else "-",
                 (m_sec or {}).get("n", 0),
                 ("%.4f" % m_sec["acc"]) if m_sec else "-",
                 ("%.4f" % m_sec["auroc"]) if m_sec and m_sec["auroc"] else "-"))

    print()
    print("== 逐 seed 配对差值（全文图 − 摘要图）==")
    print("%-4s %-3s %12s %12s %12s %12s" % ("臂", "seed", "ΔAcc(全量)", "ΔAUROC(全量)", "ΔAcc(子集)", "ΔAUROC(子集)"))
    deltas = defaultdict(list)
    for (arm, seed), v in sorted(res.items()):
        if FT not in v or ABS not in v:
            continue
        row = []
        for key in ("all", "section"):
            for metric in ("acc", "auroc"):
                a = v[FT][key].get(metric) if v[FT][key] else None
                b = v[ABS][key].get(metric) if v[ABS][key] else None
                d_ = (a - b) if (a is not None and b is not None) else None
                row.append(d_)
                if d_ is not None:
                    deltas[(arm, key, metric)].append(d_)
        print("%-4s %-3d %12s %12s %12s %12s"
              % (arm, seed, *[("%+.4f" % x) if x is not None else "-" for x in row]))
    print()
    summary = {}
    for (arm, key, metric), vals in sorted(deltas.items()):
        v = np.array(vals)
        summary["%s|%s|%s" % (arm, key, metric)] = {
            "n": int(len(v)), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "per_seed": [float(x) for x in v], "n_positive": int((v > 0).sum())}
        print("%-4s %-8s %-6s 均值 %+.4f（%d 个 seed，%d 个为正）"
              % (arm, key, metric, v.mean(), len(v), int((v > 0).sum())))

    out = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "csv": os.path.abspath(args.csv), "sections": os.path.abspath(args.sections),
           "n_section_papers_in_corpus": int(df.Paper_id.isin(sec_papers).sum()),
           "n_section_rows": len(sec_rows),
           "runs": {"%s|s%d" % k: v for k, v in res.items()},
           "paired_deltas_ft_minus_abs": summary,
           "note": "正类=假；Acc 用 argmax 口径；子集=有章节文本的行"}
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("写出 %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
