# P3 公平性补强 ①（零成本）：验证曲线对照，直接回应"三类图是不是没训够"。
# 画三条曲线：早停判据（(Macro-F1+Micro-F1)/2，就是选点用的那个）、验证 AUROC、验证 Loss。
# 用法（本机）：python plot_p3_valcurves.py --log_dir <logs/p3> --out ../results/figs/p3_valcurves.png

import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for _f in ("Microsoft YaHei", "SimHei", "SimSun"):
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# Epoch 00004 | Val_Acc .. | Val_AUROC .. | Macro-F1 .. | Micro-F1 .. | Val_Loss ..
LINE = re.compile(
    r"Epoch\s+(\d+)\s*\|\s*Val_Acc\s+([\d.]+)\s*\|\s*Val_AUROC\s+([\d.]+)\s*\|"
    r"\s*Macro-F1\s+([\d.]+)\s*\|\s*Micro-F1\s+([\d.]+)\s*\|\s*Val_Loss\s+([\d.]+)")


def parse(path):
    ep, acc, auc, mf, mif, loss = [], [], [], [], [], []
    for ln in open(path, encoding="utf-8", errors="ignore"):
        m = LINE.search(ln)
        if m:
            ep.append(int(m.group(1)))
            acc.append(float(m.group(2)))
            auc.append(float(m.group(3)))
            mf.append(float(m.group(4)))
            mif.append(float(m.group(5)))
            loss.append(float(m.group(6)))
    score = [(a + b) / 2.0 for a, b in zip(mf, mif)]
    return ep, acc, auc, loss, score


SPECS = [
    ("三类图 + 残差 (seed 0)", "C_3type_res_s0.log", "tab:red"),
    ("三类图 + 无残差 (seed 0)", "C_3type_nores_s0.log", "tab:orange"),
    ("两类图 主口径 M0 (seed 0)", "t13_all_2type_paper_M0_s0.log", "tab:blue"),
    ("两类图 + 无残差（塌缩对照, seed 0）", "C_2type_nores_s0.log", "tab:gray"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = []
    for label, fn, color in SPECS:
        p = os.path.join(args.log_dir, fn)
        if not os.path.exists(p):
            print("  [缺] %s" % fn)
            continue
        ep, acc, auc, loss, score = parse(p)
        if not ep:
            print("  [空] %s" % fn)
            continue
        i_s = max(range(len(score)), key=lambda i: score[i])
        i_a = max(range(len(auc)), key=lambda i: auc[i])
        data.append((label, ep, auc, loss, score, i_s, color))
        print("  %-34s 共 %3d 轮 | 判据峰值@第 %-3d 轮 (%.4f→末 %.4f) | AUROC 峰值@第 %-3d 轮 (%.4f→末 %.4f) | 末轮 Loss %.4f"
              % (label, ep[-1], ep[i_s], score[i_s], score[-1], ep[i_a], auc[i_a], auc[-1], loss[-1]))
    if not data:
        raise SystemExit("没有可画的数据")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for label, ep, auc, loss, score, i_s, color in data:
        axes[0].plot(ep, score, label=label, color=color, lw=1.7)
        axes[0].scatter([ep[i_s]], [score[i_s]], color=color, s=28, zorder=5)
        axes[1].plot(ep, auc, label=label, color=color, lw=1.7)
        axes[2].plot(ep, loss, label=label, color=color, lw=1.7)
    axes[0].set_ylabel("早停判据 (Macro-F1+Micro-F1)/2")
    axes[1].set_ylabel("验证集 AUROC")
    axes[2].set_ylabel("验证集 Loss")
    for ax, t in zip(axes, ["① 早停判据（选点用的就是它，圆点=被选中的轮）",
                            "② 验证 AUROC（主指标）",
                            "③ 验证 Loss（越大越过拟合）"]):
        ax.set_xlabel("Epoch")
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("P3 公平性核对：三类图在第 2–4 轮见顶后单调恶化，早停不是\"没训够\"（同协议下两类图能练到第 37–56 轮）",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print("写出 %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
