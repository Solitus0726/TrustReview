#!/usr/bin/env python3
# Verify and summarize the original-review E11 sensitivity runs.
import argparse
import json
import sys
from pathlib import Path

import dgl
import numpy as np
import pandas as pd


METRICS = ["accuracy", "macro_f1", "micro_f1", "auroc", "precision", "recall", "fpr"]
HIDDEN = [32, 64, 96, 128, 150, 200, 256]
LR = ["0.001", "0.002", "0.003", "0.004", "0.005", "0.006", "0.007", "0.008", "0.009", "0.01"]
RATIOS = ["60_20_20", "70_15_15", "80_10_10"]
SEEDS = [0, 1, 2, 3, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace/trustreview/src/trustreview/analysis/sensitivity/original")
    ap.add_argument("--e8-code", default="/workspace/trustreview/src/trustreview/training/reviewcritique/code")
    ap.add_argument("--reference-csv", default="/workspace/trustreview/src/trustreview/analysis/sensitivity/original/reference/E4_per_seed.csv")
    args = ap.parse_args()
    root = Path(args.root)
    sys.path.insert(0, args.e8_code)
    from evaluate_e8 import mean_sd, metric_dict

    graph_root = root / "data" / "graphs"
    expected = {}
    labels = {}
    for ratio in RATIOS:
        g = dgl.load_graphs(str(graph_root / f"ratio_{ratio}" / "original" / "graph.bin"))[0][0]
        test_mask = g.nodes["review"].data["test_mask"].numpy().astype(bool)
        expected[ratio] = np.flatnonzero(test_mask).astype(np.int64)
        labels[ratio] = g.nodes["review"].data["label"].numpy().astype(np.int64)
    specs = []
    for s in SEEDS:
        specs.append({"axis": "reference", "value": "original_M4_64_0.005_70_15_15", "ratio": "70_15_15", "seed": s})
    for h in HIDDEN:
        if h == 64:
            continue
        for s in SEEDS:
            specs.append({"axis": "hidden_dimension", "value": str(h), "ratio": "70_15_15", "seed": s})
    for lr in LR:
        if lr == "0.005":
            continue
        slug = lr.replace(".", "p")
        for s in SEEDS:
            specs.append({"axis": "learning_rate", "value": lr, "ratio": "70_15_15", "seed": s})
    for ratio in ["60_20_20", "80_10_10"]:
        for s in SEEDS:
            specs.append({"axis": "training_set_ratio", "value": ratio, "ratio": ratio, "seed": s})
    rows = []
    for spec in specs:
        if spec["axis"] == "reference":
            continue
        if spec["axis"] == "hidden_dimension":
            rd = root / "runs" / "hidden" / f"h{spec['value']}" / f"seed{spec['seed']}"
        elif spec["axis"] == "learning_rate":
            rd = root / "runs" / "lr" / ("lr_" + spec["value"].replace(".", "p")) / f"seed{spec['seed']}"
        else:
            rd = root / "runs" / "ratio" / f"ratio_{spec['value']}" / f"seed{spec['seed']}"
        res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
        z = np.load(rd / "test_predictions.npz", allow_pickle=True)
        uid = z["review_uid"].astype(np.int64)
        exp = expected[spec["ratio"]]
        assert len(uid) == len(exp) and set(uid.tolist()) == set(exp.tolist()), (rd, len(uid), len(exp))
        assert np.array_equal(z["label"].astype(np.int64), labels[spec["ratio"]][uid]), rd
        mm = metric_dict(z["label"], z["prob"], pred=z["logits"].argmax(axis=1))
        for k in ("accuracy", "macro_f1", "micro_f1", "auroc"):
            assert abs(mm[k] - res["test"][k]) < 1e-9, (rd, k, mm[k], res["test"][k])
        assert mm["n"] == res["test_n"]
        rows.append({**spec, "run_dir": str(rd), "best_epoch": int(res["best_epoch"]),
                     "epochs_completed": int(res["epochs_completed"]), "early_stop": bool(res["early_stop"]),
                     "best_score": float(res["best_score"]), "training_seconds": float(res["wall_seconds"]),
                     **mm})
    assert len(rows) == 85, len(rows)
    per = pd.DataFrame(rows)

    ref = pd.read_csv(args.reference_csv)
    ref = ref[(ref["group"] == "M4|2t") & (ref["seed"] < 5)].sort_values("seed")
    assert len(ref) == 5 and ref["seed"].tolist() == SEEDS
    ref_rows = []
    for r in ref.itertuples():
        ref_rows.append({"axis": "reference", "value": "original_M4_64_0.005_70_15_15",
                         "ratio": "70_15_15", "seed": int(r.seed),
                         "run_dir": str(r.source), "best_epoch": int(r.epochs),
                         "epochs_completed": int(r.epochs), "early_stop": True,
                         "best_score": float("nan"), "training_seconds": float(r.wall_seconds),
                         "accuracy": float(r.accuracy), "macro_f1": float(r.macro_f1),
                         "micro_f1": float(r.accuracy), "auroc": float(r.auroc),
                         "precision": float("nan"), "recall": float("nan"), "fpr": float("nan"),
                         "n": 2067, "n_pos": 992, "n_neg": 1075})
    per = pd.concat([pd.DataFrame(ref_rows), per], ignore_index=True)
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "E11_original_per_seed.csv", index=False)

    summary = []
    for axis in ["reference", "hidden_dimension", "learning_rate", "training_set_ratio"]:
        for value in sorted(per[per.axis == axis].value.unique()):
            g = per[(per.axis == axis) & (per.value == value)].sort_values("seed")
            assert len(g) == 5 and g.seed.tolist() == SEEDS, (axis, value, g.seed.tolist())
            row = {"axis": axis, "value": value, "n_seeds": int(len(g))}
            for m in METRICS:
                mean, sd = mean_sd(g[m].dropna().to_numpy())
                row[m + "_mean"] = mean
                row[m + "_sd"] = sd
            row["n"] = int(g["n"].iloc[0])
            row["n_pos"] = int(g["n_pos"].iloc[0])
            row["n_neg"] = int(g["n_neg"].iloc[0])
            summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "E11_original_sensitivity_summary.csv", index=False)
    print("E11_ORIGINAL_EVALUATE_OK", len(per), "rows", len(summary), "summary points")


if __name__ == "__main__":
    main()
