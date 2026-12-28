#!/usr/bin/env python3
# Verify and summarize E11 sensitivity runs against the frozen E8-B reference.

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ["accuracy", "macro_f1", "micro_f1", "auroc", "precision", "recall", "fpr"]
HIDDEN_VALUES = [32, 64, 96, 128, 150, 200, 256]
LR_VALUES = ["0.001", "0.002", "0.003", "0.004", "0.005", "0.006", "0.007", "0.008", "0.009", "0.01"]
RATIO_VALUES = ["60_20_20", "70_15_15", "80_10_10"]
SEEDS = [0, 1, 2, 3, 4]
POST_HIDDEN = {"32", "128"}
POST_LR = {"0.002", "0.004", "0.008", "0.009"}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_predictions(run_dir):
    z = np.load(Path(run_dir) / "test_predictions.npz", allow_pickle=True)
    return {"review_uid": z["review_uid"].astype(str), "label": z["label"].astype(np.int64),
            "logits": z["logits"].astype(np.float64), "prob": z["prob"].astype(np.float64)}


def run_specs(root, e8):
    specs = []
    for s in SEEDS:
        r = e8 / "runs" / "main" / "fixed" / "B" / f"seed{s}"
        specs.append({"axis": "reference", "value": "E8_B_64_0.005_70_15_15",
                      "seed": s, "run_dir": r, "manifest": e8 / "data" / "E8_assignment_manifest.csv"})
    for h in HIDDEN_VALUES:
        if h == 64:
            continue
        for s in SEEDS:
            specs.append({"axis": "hidden_dimension", "value": str(h), "seed": s,
                          "run_dir": root / "runs" / "hidden" / f"h{h}" / f"seed{s}",
                          "manifest": e8 / "data" / "E8_assignment_manifest.csv"})
    for lr in LR_VALUES:
        if lr == "0.005":
            continue
        slug = lr.replace(".", "p")
        for s in SEEDS:
            specs.append({"axis": "learning_rate", "value": lr, "seed": s,
                          "run_dir": root / "runs" / "lr" / f"lr_{slug}" / f"seed{s}",
                          "manifest": e8 / "data" / "E8_assignment_manifest.csv"})
    for ratio in RATIO_VALUES:
        if ratio == "70_15_15":
            continue
        for s in SEEDS:
            specs.append({"axis": "training_set_ratio", "value": ratio, "seed": s,
                          "run_dir": root / "runs" / "ratio" / f"ratio_{ratio}" / f"seed{s}",
                          "manifest": root / "data" / "ratio_splits" /
                                      f"E11_ratio_{ratio}_assignment_manifest.csv"})
    return specs


def expected_ids(manifest_path, ratio=False):
    m = pd.read_csv(manifest_path)
    if ratio:
        return set(m[(m.protocol == "B") & m.use_for_test & m.included].review_uid.astype(str))
    return set(m[(m.task == "fixed") & (m.protocol == "B") & m.use_for_test & m.included].review_uid.astype(str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e11-root", default="/workspace/trustreview/src/trustreview/analysis/sensitivity")
    ap.add_argument("--e8-root", default="/workspace/trustreview/src/trustreview/training/reviewcritique")
    ap.add_argument("--e8-code", default="/workspace/trustreview/src/trustreview/training/reviewcritique/code")
    ap.add_argument("--scope", choices=["priority", "full"], default="priority")
    args = ap.parse_args()
    root = Path(args.e11_root)
    e8 = Path(args.e8_root)
    sys.path.insert(0, args.e8_code)
    from evaluate_e8 import metric_dict, mean_sd
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    specs = run_specs(root, e8)
    if args.scope == "priority":
        specs = [s for s in specs if not (
            (s["axis"] == "hidden_dimension" and s["value"] in POST_HIDDEN) or
            (s["axis"] == "learning_rate" and s["value"] in POST_LR)
        )]
    rows = []
    for spec in specs:
        rd = spec["run_dir"]
        res = load_json(rd / "result.json")
        p = load_predictions(rd)
        ids = set(p["review_uid"].tolist())
        exp = expected_ids(spec["manifest"], ratio=spec["axis"] == "training_set_ratio")
        assert ids == exp, (rd, len(ids), len(exp), len(ids - exp), len(exp - ids))
        mm = metric_dict(p["label"], p["prob"], pred=p["logits"].argmax(axis=1))
        for k in ("accuracy", "macro_f1", "micro_f1", "auroc"):
            assert abs(mm[k] - res["test"][k]) < 1e-9, (rd, k, mm[k], res["test"][k])
        assert mm["n"] == res["test_n"]
        rows.append({"axis": spec["axis"], "value": spec["value"], "seed": spec["seed"],
                     "run_dir": str(rd), "best_epoch": int(res["best_epoch"]),
                     "epochs_completed": int(res["epochs_completed"]),
                     "early_stop": bool(res["early_stop"]), "best_score": float(res["best_score"]),
                     "training_seconds": float(res["wall_seconds"]), **mm})
    per = pd.DataFrame(rows)
    per.to_csv(out / "E11_sensitivity_per_seed.csv", index=False)
    rows = []
    for axis in ["reference", "hidden_dimension", "learning_rate", "training_set_ratio"]:
        for value in sorted(per[per.axis == axis].value.unique()):
            g = per[(per.axis == axis) & (per.value == value)].sort_values("seed")
            assert len(g) == 5 and g.seed.tolist() == SEEDS, (axis, value, g.seed.tolist())
            row = {"axis": axis, "value": value, "n_seeds": int(len(g))}
            for m in METRICS:
                mean, sd = mean_sd(g[m].to_numpy())
                row[m + "_mean"] = mean
                row[m + "_sd"] = sd
            row["n"] = int(g["n"].iloc[0])
            row["n_pos"] = int(g["n_pos"].iloc[0])
            row["n_neg"] = int(g["n_neg"].iloc[0])
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "E11_sensitivity_summary.csv", index=False)
    print("E11_EVALUATE_OK", len(per), "runs", len(summary), "summary points",
          "reference", len(per[per.axis == "reference"]))


if __name__ == "__main__":
    main()
