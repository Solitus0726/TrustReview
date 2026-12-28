# T3.6 图 5 重画素材（完整版）：从 run_args.json 逐个 run 读全部 7 个旋钮。
# 索引只带 lr/hidden/mp 三列，另外四个（n_layers/dropout/weight_decay/batch_size）必须读原文件，
# 否则"基准档"会被污染（第一次跑用索引时基准 n=34、均值 0.9322，把不同旋钮的 run 混在了一起）。
# 口径：数据集 all_2type_paper + 主案特征列 + 残差 true + MECCH 模型，且**恰好一个旋钮偏离基准档**。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python t36_fig5_full.py --out ~/trustreview/results/t36_fig5.json

import argparse
import glob
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np

COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"
BASE = {"lr": 0.005, "hidden_dim": 64, "n_layers": 2, "dropout": 0.5,
        "weight_decay": 0.001, "batch_size": 128, "max_mp_length": 4}
DS = "all_2type_paper"


def stat(vals):
    a = np.array([float(v) for v in vals], dtype=float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": round(float(a.mean()), 6),
            "sd": round(float(a.std(ddof=1)), 6) if a.size > 1 else None,
            "min": round(float(a.min()), 6), "max": round(float(a.max()), 6)}


def read_result(d):
    r = {}
    p = os.path.join(d, "result.txt")
    if os.path.exists(p):
        for ln in open(p, encoding="utf-8"):
            if ":" in ln:
                k, v = ln.split(":", 1)
                r[k.strip()] = v.strip()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/trustreview/results/t36_fig5.json"))
    args = ap.parse_args()

    runs = []
    for d in sorted(glob.glob("saves/MECCH/%s/*" % DS)):
        ra, rt = os.path.join(d, "run_args.json"), os.path.join(d, "result.txt")
        if not (os.path.exists(ra) and os.path.exists(rt)):
            continue
        a = json.load(open(ra, encoding="utf-8"))
        if os.path.basename(str(a.get("edge_feature") or "")) != "feat_all.npz":
            continue
        if (a.get("edge_feature_cols") or "") != COLS:
            continue
        if not bool(a.get("residual", True)):
            continue
        if str(a.get("model") or "MECCH") != "MECCH":
            continue
        if a.get("learnable_ref"):
            continue
        r = read_result(d)
        try:
            ep = int(r.get("Epochs", 0))
        except (TypeError, ValueError):
            continue
        if ep < 10:
            continue
        runs.append({"dir": d, "seed": a.get("seed"), "auroc": float(r["AUROC"]), "acc": float(r["Acc"]),
                     "epochs": ep, "knobs": {k: a.get(k) for k in BASE}})
    print("候选 run %d 个（M4 口径）" % len(runs))

    def deviate(knobs):
        out = []
        for k, v in BASE.items():
            try:
                if abs(float(knobs[k]) - float(v)) > 1e-9:
                    out.append((k, str(knobs[k])))
            except (TypeError, ValueError):
                out.append((k, str(knobs[k])))
        return out

    baseline = [r["auroc"] for r in runs if not deviate(r["knobs"])]
    curves = defaultdict(lambda: defaultdict(list))
    skipped = 0
    for r in runs:
        dv = deviate(r["knobs"])
        if len(dv) == 1:
            curves[dv[0][0]][dv[0][1]].append(r["auroc"])
        elif len(dv) > 1:
            skipped += 1

    out = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "note": "论文图 5 重画素材：主案配置（all_2type_paper + 主案五列 + 残差 true + MECCH）"
                   "上恰好一个旋钮偏离基准档；基准档 = lr0.005/hidden64/2层/dropout0.5/wd0.001/batch128/mp4",
           "n_candidate_runs": len(runs), "n_multi_deviate_skipped": skipped,
           "baseline": stat(baseline),
           "curves": {k: {lv: stat(v) for lv, v in sorted(curves[k].items())} for k in sorted(curves)},
           "runs": [{"dir": r["dir"], "seed": r["seed"], "auroc": r["auroc"], "acc": r["acc"],
                     "epochs": r["epochs"], "deviate": deviate(r["knobs"])} for r in runs]}
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("基准档 n=%d AUROC %.4f±%s" % (out["baseline"]["n"], out["baseline"]["mean"],
                                          out["baseline"]["sd"]))
    for k in sorted(out["curves"]):
        print("  %-16s %s" % (k, " | ".join(
            "%s:%.4f(n=%d)" % (lv, s["mean"], s["n"]) for lv, s in out["curves"][k].items())))
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
