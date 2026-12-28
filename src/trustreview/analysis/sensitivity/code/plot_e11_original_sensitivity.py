#!/usr/bin/env python3
# Plot the complete original-review E11 sensitivity grid.
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


METRICS = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("auroc", "AUROC")]


def row_for(summary, axis, value):
    rows = summary[(summary.axis == axis) & (summary.value.astype(str) == value)]
    if len(rows) != 1:
        raise ValueError((axis, value, len(rows)))
    return rows.iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original-root", default=str(Path(__file__).resolve().parents[1] / "original"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.original_root)
    summary = pd.read_csv(root / "results" / "E11_original_sensitivity_summary.csv")
    ref = summary[summary.axis == "reference"].iloc[0]
    hidden = []
    for value in [32, 64, 96, 128, 150, 200, 256]:
        is_ref = value == 64
        hidden.append({"x": float(value), "label": str(value) + ("\nref" if is_ref else ""),
                       "row": ref if is_ref else row_for(summary, "hidden_dimension", str(value)),
                       "reference": is_ref})
    lr = []
    for value in ["0.001", "0.002", "0.003", "0.004", "0.005", "0.006", "0.007", "0.008", "0.009", "0.01"]:
        is_ref = value == "0.005"
        lr.append({"x": float(value), "label": value + ("\nref" if is_ref else ""),
                   "row": ref if is_ref else row_for(summary, "learning_rate", value),
                   "reference": is_ref})
    ratio = []
    for i, (value, n) in enumerate([("60_20_20", 2759), ("70_15_15", 2067), ("80_10_10", 1380)]):
        is_ref = value == "70_15_15"
        ratio.append({"x": float(i), "label": value.replace("_", "/") + f"\nn={n}" + ("\nref" if is_ref else ""),
                      "row": ref if is_ref else row_for(summary, "training_set_ratio", value),
                      "reference": is_ref})
    out = Path(args.out) if args.out else root / "results" / "E11_original_sensitivity_metrics.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12})
    fig, axes = plt.subplots(3, 3, figsize=(16, 13), constrained_layout=True)
    columns = [
        (hidden, "Hidden dimension", "All points use the same fixed original test set (n=2,067)"),
        (lr, "Learning rate", "All points use the same fixed original test set (n=2,067)"),
        (ratio, "Original paper-level training ratio", "Test sets differ; each ratio reports its own absolute metrics"),
    ]
    for col, (points, title, note) in enumerate(columns):
        xs = [p["x"] for p in points]
        for row, (metric, mlabel) in enumerate(METRICS):
            ax = axes[row, col]
            ys = [float(p["row"][metric + "_mean"]) for p in points]
            errs = [float(p["row"][metric + "_sd"]) for p in points]
            ax.errorbar(xs, ys, yerr=errs, marker="o", capsize=4, linewidth=1.5,
                        color="#2764ad", ecolor="#697b8c", elinewidth=1.2)
            ref_points = [(p["x"], p["row"][metric + "_mean"]) for p in points if p["reference"]]
            ax.scatter([q[0] for q in ref_points], [q[1] for q in ref_points],
                       s=90, facecolors="#f2a93b", edgecolors="#7f4b00", zorder=5,
                       label="Original M4 reference (reused, seed0-4)")
            ax.set_title(f"{mlabel} by {title}")
            ax.set_ylabel(mlabel)
            ax.set_xlabel(title)
            ax.grid(alpha=0.25)
            ax.set_xticks(xs)
            ax.set_xticklabels([p["label"] for p in points],
                               fontsize=9 if col == 1 else 10)
            if row == 0:
                ax.text(0.0, -0.30, note, transform=ax.transAxes, fontsize=8, va="top")
            ax.legend(loc="best", fontsize=8, frameon=False)
    fig.suptitle("E11 original-data sensitivity: complete grid, five-seed mean and sample SD", fontsize=14)
    fig.savefig(out, dpi=160)
    svg = out.with_suffix(".svg")
    fig.savefig(svg)
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
                   encoding="utf-8")
    print("E11_ORIGINAL_PLOT_SAVED", out, svg)


if __name__ == "__main__":
    main()
