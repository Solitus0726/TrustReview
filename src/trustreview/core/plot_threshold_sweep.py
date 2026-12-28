# T2.2 的阈值扫描图（本机画，数据来自服务器 p2_analysis.py 的 t22_threshold_sweep.csv）。
# 出两张图：
#   ① 阈值-指标曲线：各臂在测试集上的 Acc / Macro-F1 / 正类 F1（BinF1）随阈值变化（跨 seed 均值，带 ±1sd 带）；
#   ② 阈值-精度-召回：主案 M4 与基线 M0 的 TPR / FPR / 精度随阈值变化（用来说明"阈值往哪边挪会怎样"）。
# 注意：曲线只用于画图与诊断；阈值本身是在**验证集**上选的（方案 §6.1），测试集只评一次。
# 用法（本机，工作目录 /workspace/trustreview）：
#   python "Full Experiments/code/plot_threshold_sweep.py" --csv "Full Experiments/results/t22_threshold_sweep.csv" \
#       --out_dir "Full Experiments/results/figs"

import argparse
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "DejaVu Sans"   # 图里只用英文标签，避免中文字体缺失


def load(path):
    d = defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d[r["arm"]].append(r)
    out = {}
    for arm, rows in d.items():
        thr = sorted({float(r["thr"]) for r in rows})
        out[arm] = {"thr": np.array(thr)}
        for metric in ("acc", "macro_f1", "bin_f1", "tpr", "fpr"):
            mean, sd = [], []
            for t in thr:
                v = np.array([float(r[metric]) for r in rows if float(r["thr"]) == t])
                mean.append(v.mean())
                sd.append(v.std(ddof=1) if len(v) > 1 else 0.0)
            out[arm][metric + "_mean"] = np.array(mean)
            out[arm][metric + "_sd"] = np.array(sd)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    data = load(args.csv)
    os.makedirs(args.out_dir, exist_ok=True)
    arms = [a for a in ("M0", "M1", "M2", "M3", "M4", "M6", "M7") if a in data]

    # ① 阈值-指标曲线
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
    for ax, metric, title in zip(axes, ("acc", "macro_f1", "bin_f1"),
                                 ("Accuracy", "Macro-F1", "Positive-class F1 (fake)")):
        for arm in arms:
            m = data[arm][metric + "_mean"]
            s = data[arm][metric + "_sd"]
            lw = 2.2 if arm == "M4" else 1.2
            ax.plot(data[arm]["thr"], m, label=arm, linewidth=lw)
            ax.fill_between(data[arm]["thr"], m - s, m + s, alpha=0.15, linewidth=0)
        ax.axvline(0.5, color="gray", linestyle=":", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("threshold on P(fake)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("test-set score")
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Threshold sweep on the paper-grouped test split (mean ±1 sd over seeds; "
                 "threshold is chosen on validation, not here)", fontsize=10)
    fig.tight_layout()
    p1 = os.path.join(args.out_dir, "t22_threshold_metrics.png")
    fig.savefig(p1, dpi=160)
    print("写出", p1)

    # ② 主案 vs 基线的 TPR/FPR/精度
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for arm, style in (("M0", "--"), ("M4", "-")):
        if arm not in data:
            continue
        ax.plot(data[arm]["thr"], data[arm]["tpr_mean"], style, label="%s TPR (concat fake)" % arm, linewidth=2)
        ax.plot(data[arm]["thr"], data[arm]["fpr_mean"], style, label="%s FPR (other real)" % arm, linewidth=1.4)
    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("threshold on P(fake)")
    ax.set_ylabel("rate")
    ax.set_title("M4 (main) vs M0 (baseline): TPR / FPR vs threshold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p2 = os.path.join(args.out_dir, "t22_threshold_tpr_fpr.png")
    fig.savefig(p2, dpi=160)
    print("写出", p2)


if __name__ == "__main__":
    main()
