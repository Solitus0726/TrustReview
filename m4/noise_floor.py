# T2.4 噪声底与等效界复核（实验计划 2026-09-20 追加，**必须在看任何臂间对比之前跑**）：
# 用主配置自身某个臂的多种子结果算 Acc / AUROC / Macro-F1 的种子标准差，与方案 §6.4/§1.4 用的历史估计
# （Acc 0.0067、AUROC 0.0092，来自历史 7 次同配置重复）比较；若实测超过历史估计的 1.5 倍，就更新噪声底
# 与 ±0.01 等效界（或提高种子数），并把修订如实记为"在看到 M0 的种子方差之后、任何臂间比较之前"作出。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python noise_floor.py --index ~/trustreview/results/run_index.tsv --arm M0 --out ~/trustreview/results/t24_noise_floor.json

import argparse
import csv
import json
import os
from datetime import datetime

import numpy as np

HIST = {"acc": 0.0067, "auroc": 0.0092}   # 方案 §1.4：历史 7 次重复的样本标准差（ddof=1）
EQUIV_BOUND = 0.01
RATIO_TRIGGER = 1.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="index_runs.py 产出的 run 总表 TSV")
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--arm", default="M0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = []
    with open(args.index, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r.get("dataset") or "").strip() != args.dataset:
                continue
            if (r.get("arm") or "").strip() != args.arm:
                continue
            if (r.get("status") or "").strip() != "done":
                continue
            try:
                rows.append({"dir": r["dir"], "seed": int(r["seed"]),
                             "acc": float(r["acc"]), "auroc": float(r["auroc"]),
                             "macro_f1": float(r["macro_f1"]) if r.get("macro_f1") else None,
                             "epochs": r.get("epochs")})
            except (TypeError, ValueError):
                continue
    rows.sort(key=lambda x: x["seed"])
    if len(rows) < 3:
        raise SystemExit("可用的 %s/%s run 只有 %d 个，不足以估噪声底" % (args.dataset, args.arm, len(rows)))

    print("臂 %s（%s）可用 run %d 个，seed = %s" % (args.arm, args.dataset, len(rows),
                                                 ",".join(str(r["seed"]) for r in rows)))
    out = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "dataset": args.dataset, "arm": args.arm, "n_seeds": len(rows),
           "seeds": [r["seed"] for r in rows], "runs": rows,
           "historical_estimate": HIST, "equiv_bound": EQUIV_BOUND,
           "trigger_ratio": RATIO_TRIGGER}
    verdict = {}
    for key in ("acc", "auroc", "macro_f1"):
        vals = np.array([r[key] for r in rows if r.get(key) is not None], dtype=float)
        if len(vals) < 3:
            continue
        sd1 = float(vals.std(ddof=1))
        sd0 = float(vals.std(ddof=0))
        mean = float(vals.mean())
        med = float(np.median(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        rec = {"mean": mean, "median": med, "iqr": iqr, "sd_ddof1": sd1, "sd_ddof0": sd0,
               "min": float(vals.min()), "max": float(vals.max())}
        if key in HIST:
            ratio = sd1 / HIST[key]
            rec["historical_sd"] = HIST[key]
            rec["ratio_vs_historical"] = ratio
            rec["exceeds_trigger"] = bool(ratio > RATIO_TRIGGER)
        out[key] = rec
        print("  %-9s 均值 %.4f 中位 %.4f IQR %.4f | 样本标准差 %.4f（ddof=0 %.4f）| 极差 %.4f"
              % (key, mean, med, iqr, sd1, sd0, rec["max"] - rec["min"]))
        if key in HIST:
            print("            对历史估计 %.4f 的倍数 %.2f → %s"
                  % (HIST[key], rec["ratio_vs_historical"],
                     "**超过 1.5 倍触发线**" if rec["exceeds_trigger"] else "未超过触发线"))

    need = any(out[k].get("exceeds_trigger") for k in ("acc", "auroc") if k in out)
    # 建议的等效界：取实测 std 的 1.5 倍与历史值对应界（0.01）中较大者，向上取整到 0.005
    suggested = {}
    for key, bound_key in (("acc", "acc"), ("auroc", "auroc")):
        if key in out:
            s = out[key]["sd_ddof1"]
            cand = max(EQUIV_BOUND, 1.5 * s)
            suggested[key] = float(np.ceil(cand / 0.005) * 0.005)
    out["verdict"] = {
        "exceeds_trigger": need,
        "suggested_equiv_bound_from_acc": suggested.get("acc"),
        "suggested_equiv_bound_from_auroc": suggested.get("auroc"),
        "note": ("实测种子标准差超过历史估计 1.5 倍 → 按方案 §6.4/§1.4 更新噪声底与等效界（记为"
                 "在看到 %s 的种子方差之后、任何臂间比较之前作出的修订）" % args.arm) if need else
                ("实测种子标准差与历史估计相当（未超 1.5 倍）→ 噪声底与 ±0.01 等效界维持不动，"
                 "记录为复核通过"),
    }
    print("判定：%s" % out["verdict"]["note"])
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("写出 %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
