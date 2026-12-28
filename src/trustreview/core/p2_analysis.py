# T2.1/T2.2 主表与分析：两版阈值（argmax / 验证集选阈值）+ 四条互补类 AUC + 误差分解。
# 输入：run 总表（index_runs.py）、每个 run 的 test_predictions.npz（训练时落盘）、
#       dump_run_probs.py 产出的全节点概率（验证集选阈值用）。
# 口径（照方案 §6.1）：
#   * 主表 Acc/F1 用 logits.argmax；另设"验证集选阈值"版，阈值在**验证集**上最大化 Macro-F1（不分 venue/来源），
#     测试集只评一次；两版分别标注 argmax 与 val-threshold，不混列。
#   * 分型一律用"子集 vs 互补类"的二类 AUC，正类写明（这里正类 = 假的那一方）。
#   * 输出 JSON + 屏幕上的 markdown 表；阈值扫描明细另存 CSV。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python p2_analysis.py --index ~/trustreview/results/p2_run_index.tsv --dataset all_2type_paper \
#       --probs_dir ~/trustreview/results/p2_probs --out ~/trustreview/results/t21_main_table.json \
#       --sweep_out ~/trustreview/results/t22_threshold_sweep.csv

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ARMS = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]
# 四条互补类（名字沿用方案 §2.3/§5.5）；正类逐条写明，一律取"假"的那一方，保证 AUC 越大越好：
#   ORIG vs CONCAT → 正类 CONCAT；ORIG vs LLM假 → 正类 LLM假；
#   LLM真 vs LLM假 → 正类 LLM假；CONCAT vs LLM假 → 正类 LLM假（难假 vs 易假，越大表示越能把易假排在难假之上）
PAIRS = [("ORIG", "CONCAT"), ("ORIG", "LLM假"), ("LLM真", "LLM假"), ("CONCAT", "LLM假")]
POSITIVE = {("ORIG", "CONCAT"): "CONCAT", ("ORIG", "LLM假"): "LLM假",
            ("LLM真", "LLM假"): "LLM假", ("CONCAT", "LLM假"): "LLM假"}


def positive_of(pos, neg):
    return POSITIVE[(pos, neg)]
AUTHOR_RE = re.compile(r"(?i)(\bwe (would like to |sincerely )?thank (the |all )?reviewers?\b|"
                       r"\bwe thank (the )?reviewers?\b|^\s*(rebuttal|author response)\b)")


def kinds_of(df):
    lab = df["label"].to_numpy().astype(int)
    src = df["source"].astype(str).to_numpy()
    kind = np.where(lab == 0, np.where(src == "LLM", "LLM真", "ORIG"),
                    np.where(src == "LLM", "LLM假", "CONCAT"))
    return kind


def metrics_argmax(label, prob):
    pred = (prob > 0.5).astype(int)
    return {"acc": float((pred == label).mean()),
            "auroc": float(roc_auc_score(label, prob)) if len(set(label.tolist())) > 1 else None,
            "macro_f1": float(f1_score(label, pred, average="macro")),
            "micro_f1": float(f1_score(label, pred, average="micro"))}


def metrics_at(label, prob, thr):
    pred = (prob > thr).astype(int)
    tp = int(((pred == 1) & (label == 1)).sum())
    fp = int(((pred == 1) & (label == 0)).sum())
    fn = int(((pred == 0) & (label == 1)).sum())
    tn = int(((pred == 0) & (label == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1_pos = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"thr": float(thr), "acc": float((pred == label).mean()),
            "macro_f1": float(f1_score(label, pred, average="macro")),
            "bin_f1": float(f1_pos), "tpr": rec, "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "precision": prec, "recall": rec,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def best_threshold(label, prob, criterion="macro_f1"):
    best, best_v = 0.5, -1.0
    for thr in np.arange(0.05, 0.951, 0.01):
        pred = (prob > thr).astype(int)
        v = f1_score(label, pred, average="macro") if criterion == "macro_f1" else (pred == label).mean()
        if v > best_v:
            best, best_v = float(thr), float(v)
    return best, best_v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--probs_dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sweep_out", default="")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    kind = kinds_of(df)
    words = df["review"].fillna("").astype(str).str.split().str.len().to_numpy()
    author = df["review"].fillna("").astype(str).str.contains(AUTHOR_RE).to_numpy()
    short = words < 100

    runs = defaultdict(dict)
    with open(args.index, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r.get("dataset") or "") != args.dataset or (r.get("status") or "") != "done":
                continue
            if r["arm"] in ARMS:
                runs[r["arm"]][int(r["seed"])] = r["dir"]

    # 逐 run 指标
    per_run = defaultdict(list)
    sweep_rows = []
    for arm in ARMS:
        for seed in sorted(runs.get(arm, {})):
            run_dir = runs[arm][seed]
            z = np.load(os.path.join(run_dir, "test_predictions.npz"), allow_pickle=False)
            nid = z["node_id"].astype(np.int64)
            prob = np.asarray(z["prob"])[:, 1].astype(np.float64)
            label = np.asarray(z["label"]).astype(np.int64).ravel()
            rec = {"arm": arm, "seed": seed, "dir": run_dir, "n_test": int(len(nid))}
            rec["argmax"] = metrics_argmax(label, prob)
            kk = kind[nid]
            rec["subtype_argmax"] = {}
            for pos, neg in PAIRS:
                m = np.isin(kk, (pos, neg))
                posc = positive_of(pos, neg)
                y = (kk[m] == posc).astype(int)
                rec["subtype_argmax"]["%s_vs_%s" % (pos, neg)] = {
                    "auc_pos_%s" % posc: float(roc_auc_score(y, prob[m])), "n": int(m.sum())}
            if args.probs_dir:
                pz = os.path.join(args.probs_dir, "%s_s%d.npz" % (arm, seed))
                if os.path.exists(pz):
                    d = np.load(pz, allow_pickle=False)
                    P, Y = d["prob"].astype(np.float64), d["label"].astype(np.int64)
                    mtr, mva, mte = d["mask_train"], d["mask_val"], d["mask_test"]
                    thr, val_v = best_threshold(Y[mva], P[mva], "macro_f1")
                    thr_acc, val_a = best_threshold(Y[mva], P[mva], "acc")
                    # 验证集概率与训练时落盘的测试概率一致性自查（应逐位接近）
                    same = np.max(np.abs(P[mte] - prob[np.argsort(nid)]) ) if mte.sum() == len(prob) else None
                    rec["val_threshold"] = metrics_at(Y[mte], P[mte], thr)
                    rec["val_threshold"]["thr_val_macro_f1"] = val_v
                    rec["val_threshold"]["max_acc"] = metrics_at(Y[mte], P[mte], thr_acc)
                    rec["val_threshold"]["thr_val_acc"] = val_a
                    rec["sanity_max_abs_diff_val_prob_vs_test_prob"] = None if same is None else float(same)
                    # 阈值扫描（测试集曲线只用于画图与诊断，不做选择）
                    for t in np.arange(0.05, 0.951, 0.05):
                        mm = metrics_at(Y[mte], P[mte], float(t))
                        sweep_rows.append({"arm": arm, "seed": seed, "thr": float(t), **{
                            k: mm[k] for k in ("acc", "macro_f1", "bin_f1", "tpr", "fpr")}})
                    # 误差分解（val-threshold 版，用测试行）
                    te_idx = np.where(mte)[0]
                    pred = (P[mte] > thr).astype(int)
                    yte = Y[mte]
                    kte = kind[te_idx]
                    decomp = {}
                    for name, mask in (("拼接假", kte == "CONCAT"), ("LLM假", kte == "LLM假"),
                                       ("其余真", kte == "ORIG"), ("LLM真", kte == "LLM真"),
                                       ("疑似作者回复", author[te_idx]), ("极短(<100词)", short[te_idx])):
                        if mask.sum() == 0:
                            continue
                        if name in ("拼接假", "LLM假"):
                            err = float((pred[mask] == 0).mean())     # 漏检率
                            other = "漏检率"
                        else:
                            err = float((pred[mask] == 1).mean())     # 误伤率
                            other = "误伤率"
                        decomp[name] = {"n": int(mask.sum()), other: err}
                    rec["error_decomposition_val_threshold"] = decomp
            per_run[arm].append(rec)

    # 按臂汇总
    summary = {}
    for arm in ARMS:
        recs = per_run.get(arm, [])
        if not recs:
            continue
        row = {"n_seeds": len(recs), "seeds": [r["seed"] for r in recs]}
        for key in ("acc", "auroc", "macro_f1", "micro_f1"):
            v = np.array([r["argmax"][key] for r in recs if r["argmax"][key] is not None], dtype=float)
            row["argmax_" + key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
        if "val_threshold" in recs[0]:
            for key in ("acc", "macro_f1", "bin_f1", "tpr", "fpr", "precision", "recall"):
                v = np.array([r["val_threshold"][key] for r in recs], dtype=float)
                row["valthr_" + key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
            v = np.array([r["val_threshold"]["thr"] for r in recs], dtype=float)
            row["valthr_thr"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                                 "per_seed": v.tolist()}
            for key in ("acc", "macro_f1"):
                v = np.array([r["val_threshold"]["max_acc"][key] for r in recs], dtype=float)
                row["valthr_maxacc_" + key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
        for pos, neg in PAIRS:
            k = "%s_vs_%s" % (pos, neg)
            posc = positive_of(pos, neg)
            v = np.array([r["subtype_argmax"][k]["auc_pos_%s" % posc] for r in recs
                          if k in r.get("subtype_argmax", {})], dtype=float)
            n = [r["subtype_argmax"][k]["n"] for r in recs if k in r.get("subtype_argmax", {})]
            if len(v):
                row["subtype_" + k] = {"auc_mean": float(v.mean()),
                                       "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n_rows": int(n[0])}
        if "error_decomposition_val_threshold" in recs[0]:
            dec = {}
            for name in recs[0]["error_decomposition_val_threshold"]:
                v = np.array([r["error_decomposition_val_threshold"][name].get("漏检率",
                              r["error_decomposition_val_threshold"][name].get("误伤率"))
                              for r in recs if name in r.get("error_decomposition_val_threshold", {})], dtype=float)
                n = recs[0]["error_decomposition_val_threshold"][name]["n"]
                kindn = "漏检率" if ("漏检率" in recs[0]["error_decomposition_val_threshold"][name]) else "误伤率"
                dec[name] = {"n_rows": n, kindn: float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
            row["error_decomposition"] = dec
        summary[arm] = row

    out = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "dataset": args.dataset, "index": os.path.abspath(args.index),
           "note": "argmax = logits.argmax 口径；val-threshold = 验证集最大化 Macro-F1 的阈值，测试集只评一次；"
                   "分型 AUC 正类 = 假的那一方（CONCAT / LLM假）",
           "summary": summary, "per_run": {k: v for k, v in per_run.items()}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    if args.sweep_out and sweep_rows:
        with open(args.sweep_out, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sweep_rows[0].keys()))
            w.writeheader()
            w.writerows(sweep_rows)

    # 打印 markdown 表
    def ms(d, k):
        return "%.4f±%.4f" % (d[k]["mean"], d[k]["sd"]) if k in d else "—"
    print("| 臂 | n | Acc (argmax) | AUROC | Macro-F1 | Acc (val-thr) | Macro-F1 (val-thr) | BinF1 (val-thr) | 阈值 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        if arm not in summary:
            continue
        s = summary[arm]
        print("| %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            arm, s["n_seeds"], ms(s, "argmax_acc"), ms(s, "argmax_auroc"), ms(s, "argmax_macro_f1"),
            ms(s, "valthr_acc"), ms(s, "valthr_macro_f1"), ms(s, "valthr_bin_f1"),
            ("%.3f±%.3f" % (s["valthr_thr"]["mean"], s["valthr_thr"]["sd"])) if "valthr_thr" in s else "—"))
    print()
    print("| 臂 | ORIG vs CONCAT | ORIG vs LLM假 | LLM真 vs LLM假 | CONCAT vs LLM假 |")
    print("| 正类 → | CONCAT | LLM假 | LLM假 | LLM假 |")
    print("|---|---|---|---|---|")
    for arm in ARMS:
        if arm not in summary:
            continue
        s = summary[arm]
        cells = []
        for pos, neg in PAIRS:
            k = "subtype_%s_vs_%s" % (pos, neg)
            cells.append("%.4f±%.4f" % (s[k]["auc_mean"], s[k]["sd"]) if k in s else "—")
        print("| %s | %s |" % (arm, " | ".join(cells)))
    print()
    print("误差分解（val-threshold 口径，均值）：")
    for arm in ("M0", "M4"):
        if arm in summary and "error_decomposition" in summary[arm]:
            print("  %s: %s" % (arm, json.dumps(summary[arm]["error_decomposition"], ensure_ascii=False)))
    print("写出 %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
