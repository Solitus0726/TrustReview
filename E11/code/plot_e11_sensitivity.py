#!/usr/bin/env python3
# Plot E11 priority sensitivity points. The deferred grid points are not imputed.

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


def series(summary):
    ref = summary[summary.axis == "reference"].iloc[0]
    hidden = [{"x": 64.0, "label": "64\nE8 ref", "row": ref, "reference": True}]
    for value in [96, 150, 200, 256]:
        hidden.append({"x": float(value), "label": str(value),
                       "row": row_for(summary, "hidden_dimension", str(value)), "reference": False})
    lr = []
    for value in ["0.001", "0.003", "0.005", "0.006", "0.007", "0.01"]:
        is_ref = value == "0.005"
        lr.append({"x": float(value), "label": value + ("\nE8 ref" if is_ref else ""),
                   "row": ref if is_ref else row_for(summary, "learning_rate", value),
                   "reference": is_ref})
    ratio = [{"x": 0.0, "label": "60/20/20", "row": row_for(summary, "training_set_ratio", "60_20_20"), "reference": False},
             {"x": 1.0, "label": "70/15/15\nE8 ref", "row": ref, "reference": True},
             {"x": 2.0, "label": "80/10/10", "row": row_for(summary, "training_set_ratio", "80_10_10"), "reference": False}]
    return hidden, lr, ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e11-root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.e11_root)
    summary = pd.read_csv(root / "results" / "E11_sensitivity_summary.csv")
    hidden, lr, ratio = series(summary)
    out = Path(args.out) if args.out else root / "results" / "E11_sensitivity_metrics.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12})
    fig, axes = plt.subplots(3, 3, figsize=(16, 13), constrained_layout=True)
    columns = [
        (hidden, "Hidden dimension",
         "Priority points 64(ref),96,150,200,256; deferred 32,128 not run"),
        (lr, "Learning rate",
         "Priority points .001,.003,.005(ref),.006,.007,.01; deferred .002,.004,.008,.009 not run"),
        (ratio, "Target paper-level training ratio",
         "Test n=76,58,39 for 60/20/20,70/15/15,80/10/10; different test sets"),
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
                       label="E8 reference (reused, seed0-4)")
            ax.set_title(f"{mlabel} by {title}")
            ax.set_ylabel(mlabel)
            ax.set_xlabel(title)
            ax.grid(alpha=0.25)
            ax.set_xticks(xs)
            ax.set_xticklabels([p["label"] for p in points],
                               fontsize=9 if col == 1 else 10)
            if row == 0:
                ax.text(0.0, -0.28, note, transform=ax.transAxes, fontsize=8, va="top")
            ax.legend(loc="best", fontsize=8, frameon=False)
    fig.suptitle("E11 priority sensitivity: five-seed mean and sample SD. Priority points only, no interpolation.",
                 fontsize=14)
    fig.savefig(out, dpi=160)
    svg = out.with_suffix(".svg")
    fig.savefig(svg)
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
                   encoding="utf-8")
    print("E11_PLOT_SAVED", out, out.with_suffix(".svg"))


if __name__ == "__main__":
    main()
