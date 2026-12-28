# P3 fairness reinforcement 1 (zero cost): validation curve comparison, directly addressing "were the three-class graphs undertrained".
# Plot three curves: the early-stopping criterion ((Macro-F1+Micro-F1)/2, the one used for checkpoint selection), validation AUROC, and validation loss.
# Usage (local): python plot_p3_valcurves.py --log_dir <logs/p3> --out ../results/figs/p3_valcurves.png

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
    ('Three-type graphs + residual (seed 0)', "C_3type_res_s0.log", "tab:red"),
    ('Three-type graphs + no residual (seed 0)', "C_3type_nores_s0.log", "tab:orange"),
    ('Two-type graph main protocol M0 (seed 0)', "t13_all_2type_paper_M0_s0.log", "tab:blue"),
    ('Two-type graph + no residual (collapse control, seed 0)', "C_2type_nores_s0.log", "tab:gray"),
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
            print('  [missing] %s' % fn)
            continue
        ep, acc, auc, loss, score = parse(p)
        if not ep:
            print('  [empty] %s' % fn)
            continue
        i_s = max(range(len(score)), key=lambda i: score[i])
        i_a = max(range(len(auc)), key=lambda i: auc[i])
        data.append((label, ep, auc, loss, score, i_s, color))
        print('  %-34s total %3d rounds | criterion peak@round %-3d (%.4f→final %.4f) | AUROC peak@round %-3d (%.4f→final %.4f) | final-round Loss %.4f'
              % (label, ep[-1], ep[i_s], score[i_s], score[-1], ep[i_a], auc[i_a], auc[-1], loss[-1]))
    if not data:
        raise SystemExit('No data available to plot')

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for label, ep, auc, loss, score, i_s, color in data:
        axes[0].plot(ep, score, label=label, color=color, lw=1.7)
        axes[0].scatter([ep[i_s]], [score[i_s]], color=color, s=28, zorder=5)
        axes[1].plot(ep, auc, label=label, color=color, lw=1.7)
        axes[2].plot(ep, loss, label=label, color=color, lw=1.7)
    axes[0].set_ylabel('Early stopping criterion (Macro-F1+Micro-F1)/2')
    axes[1].set_ylabel('Validation set AUROC')
    axes[2].set_ylabel('Validation set Loss')
    for ax, t in zip(axes, ['1 Early-stopping criterion (this is what was used for selection; dots = selected epochs)',
                            '2 Validation AUROC (primary metric)',
                            '3 Validation Loss (higher = more overfitting)']):
        ax.set_xlabel("Epoch")
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle('P3 fairness check: the three graph types peak at rounds 2–4 and then monotonically worsen; early stopping is not "not trained enough" (under the same protocol, two graph types can train to rounds 37–56)',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print('Write out %s' % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
