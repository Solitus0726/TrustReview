#!/usr/bin/env python
"""Audit the archived M4/M0 assets before reusing their predictions in E4."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


M4_RUNS = {0: "15", 1: "16", 2: "17", 3: "18", 4: "19",
           5: "21", 6: "20", 7: "24", 8: "22", 9: "27"}
M0_2T_RUNS = {0: "2", 1: "4", 2: "6", 3: "9", 4: "8",
              5: "10", 6: "11", 7: "12", 8: "13", 9: "14"}
M0_3T_RUNS = {0: "2", 1: "5", 2: "6", 3: "8", 4: "11"}
EXPECTED_BASE_GRAPH_SHA = "3caf56f0c4e8bb5420974bd5f115fa9faa74237b1a66e4f9f0f009a115542bbc"
EXPECTED_FEATURE_SHA = "00b688c22e82dbf703f627e4fe94d91bd94201d97a43ac195345d0837efc0b3a"
FEATURE_COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"
COMMON_CONFIG = {
    "model": "MECCH",
    "task": "node_classification",
    "edge_weight": "ones",
    "residual": True,
    "split_by_paper": True,
    "max_mp_length": 4,
    "hidden_dim": 64,
    "lr": 0.005,
    "dropout": 0.5,
    "weight_decay": 0.001,
    "batch_size": 128,
    "n_layers": 2,
    "n_heads": 8,
    "context_encoder": "mean",
    "metapath_fusion": "conv",
    "layer_norm": True,
    "use_self_loop": True,
    "n_epochs": 500,
    "patience": 50,
    "no_text": False,
    "no_eabout": False,
    "no_ewrite": False,
    "no_ereview": False,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics_from_predictions(pred_path):
    z = np.load(pred_path)
    labels = z["label"].astype(np.int64)
    logits = z["logits"]
    probs = z["prob"]
    pred = logits.argmax(axis=1)
    return {
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "accuracy": float(accuracy_score(labels, pred)),
        "auroc": float(roc_auc_score(labels, probs[:, 1])),
    }


def parse_result(path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ": " in line:
            key, value = line.split(": ", 1)
            values[key.strip()] = value.strip()
    return {
        "epochs": int(values["Epochs"]) if "Epochs" in values else None,
        "wall_seconds": float(values["WallSeconds"]) if "WallSeconds" in values else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=r"/workspace/trustreview")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    full = root / "Full Experiments"
    archive = full / "server_archive/trustreview/proj/saves/MECCH"
    split_path = root / 'paper_revision/stage_1/E1/data/e1_split.csv'

    report = {"created_at": datetime.now().isoformat(timespec="seconds"), "checks": [],
              "assets": {}, "metrics": {}}

    def check(name, condition, detail=None):
        report["checks"].append({"name": name, "passed": bool(condition), "detail": detail})
        if not condition:
            raise AssertionError("{}: {!r}".format(name, detail))

    graph_path = full / "code/data/all_2type_paper/graph.bin"
    feat_path = full / "code/data/arm_weights/feat_all.npz"
    csv_path = full / "code/data/rebu_reviews/dataset0416_rebuttal.csv"
    check("base_graph_sha256", sha256_file(graph_path) == EXPECTED_BASE_GRAPH_SHA, sha256_file(graph_path))
    check("feature_npz_sha256", sha256_file(feat_path) == EXPECTED_FEATURE_SHA, sha256_file(feat_path))
    report["assets"] = {
        "base_graph": str(graph_path), "base_graph_sha256": sha256_file(graph_path),
        "feature_npz": str(feat_path), "feature_npz_sha256": sha256_file(feat_path),
        "csv": str(csv_path), "csv_sha256": sha256_file(csv_path),
        "e1_split": str(split_path), "e1_split_sha256": sha256_file(split_path),
    }

    split = pd.read_csv(split_path)
    test_rows = split.loc[split["split"] == "test", "row_id"].to_numpy(dtype=np.int64)
    test_labels = split.loc[split["split"] == "test", "label"].to_numpy(dtype=np.int64)
    check("test_rows", len(test_rows) == 2067 and np.array_equal(test_rows, np.sort(test_rows)),
          {"n": int(len(test_rows)), "first": test_rows[:5].tolist()})

    for label, dataset, runs in (
        ("M4_2t", "all_2type_paper", M4_RUNS),
        ("M0_2t", "all_2type_paper", M0_2T_RUNS),
        ("M0_3t", "all_3type_paper", M0_3T_RUNS),
    ):
        report["assets"][label] = {}
        report["metrics"][label] = {}
        for seed, rid in runs.items():
            run = archive / dataset / rid
            run_args = json.loads((run / "run_args.json").read_text(encoding="utf-8"))
            for key, value in COMMON_CONFIG.items():
                check("{}_{}_run_{}".format(label, seed, key), run_args.get(key) == value,
                      {"got": run_args.get(key), "want": value})
            check("{}_{}_seed".format(label, seed), int(run_args["seed"]) == seed, run_args.get("seed"))
            check("{}_{}_dataset".format(label, seed), run_args.get("dataset") == dataset, run_args.get("dataset"))
            if label == "M4_2t":
                check("{}_{}_feature_cols".format(label, seed), run_args.get("edge_feature_cols") == FEATURE_COLS,
                      run_args.get("edge_feature_cols"))
                check("{}_{}_feature_path".format(label, seed),
                      str(run_args.get("edge_feature", "")).endswith("arm_weights/feat_all.npz"),
                      run_args.get("edge_feature"))
            else:
                check("{}_{}_no_feature".format(label, seed), run_args.get("edge_feature") == "none",
                      run_args.get("edge_feature"))
            pred_path = run / "test_predictions.npz"
            z = np.load(pred_path)
            check("{}_{}_node_ids".format(label, seed), np.array_equal(z["node_id"], test_rows))
            check("{}_{}_labels".format(label, seed), np.array_equal(z["label"], test_labels))
            met = metrics_from_predictions(pred_path)
            report["metrics"][label][str(seed)] = met
            report["assets"][label][str(seed)] = {
                "run_dir": str(run), "test_predictions": str(pred_path),
                "test_predictions_sha256": sha256_file(pred_path),
                "run_args_sha256": sha256_file(run / "run_args.json"),
                **parse_result(run / "result.txt"),
            }

    for label, n in (("M4_2t", 10), ("M0_2t", 10), ("M0_3t", 5)):
        arr = np.array([[report["metrics"][label][str(s)][m] for m in ("macro_f1", "accuracy", "auroc")]
                        for s in range(n)])
        report["metrics"][label + "_summary"] = {
            "n": n, "mean": dict(zip(("macro_f1", "accuracy", "auroc"), arr.mean(0).tolist())),
            "sample_std": dict(zip(("macro_f1", "accuracy", "auroc"), arr.std(0, ddof=1).tolist())),
        }
    report["n_checks"] = len(report["checks"])
    report["all_passed"] = all(c["passed"] for c in report["checks"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("audit passed", report["all_passed"], "checks", report["n_checks"])
    print(json.dumps(report["metrics"]["M4_2t_summary"], ensure_ascii=False))
    print(json.dumps(report["metrics"]["M0_3t_summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
