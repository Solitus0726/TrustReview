#!/usr/bin/env python3
# Audit the completed original-review E11 grid from the local small artifacts.
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    root = Path(__file__).resolve().parents[1] / "original"
    results = root / "results"
    per = pd.read_csv(results / "E11_original_per_seed.csv")
    summary = pd.read_csv(results / "E11_original_sensitivity_summary.csv")
    assert len(per) == 90 and len(summary) == 18
    assert per.groupby("axis").size().to_dict() == {
        "hidden_dimension": 30, "learning_rate": 45, "reference": 5, "training_set_ratio": 10
    }
    assert set(per["seed"].unique()) == {0, 1, 2, 3, 4}
    counts = per.groupby(["axis", "value"]).size()
    assert int(counts[counts != 5].sum()) == 0
    assert len(counts) == 18
    checked = 0
    ratios = {"60_20_20": 2759, "70_15_15": 2067, "80_10_10": 1380}
    for row in per.itertuples():
        if row.axis == "reference":
            assert row.n == 2067 and row.n_pos == 992 and row.n_neg == 1075
            continue
        if row.axis == "hidden_dimension":
            rd = results / "hidden" / f"h{row.value}" / f"seed{row.seed}"
            expected_hidden, expected_lr = int(row.value), 0.005
        elif row.axis == "learning_rate":
            slug = row.value.replace(".", "p")
            rd = results / "lr" / f"lr_{slug}" / f"seed{row.seed}"
            expected_hidden, expected_lr = 64, float(row.value)
        else:
            rd = results / "ratio" / f"ratio_{row.value}" / f"seed{row.seed}"
            expected_hidden, expected_lr = 64, 0.005
        result = json.loads((rd / "result.json").read_text(encoding="utf-8"))
        cfg = result["config"]
        assert result["e11_axis"] == row.axis and str(result["e11_value"]) == str(row.value)
        assert int(result["seed"]) == int(row.seed)
        assert int(cfg["hidden_dim"]) == expected_hidden
        assert abs(float(cfg["lr"]) - expected_lr) < 1e-15
        assert cfg["n_layers"] == 2 and cfg["dropout"] == 0.5 and cfg["weight_decay"] == 0.001
        assert cfg["batch_size"] == 128 and cfg["n_epochs"] == 500 and cfg["patience"] == 50
        assert cfg["context_encoder"] == "mean" and cfg["residual"] is True
        assert not result.get("smoke", False)
        assert result["early_stop"] and result["epochs_completed"] == len(pd.read_csv(rd / "history.csv"))
        assert row.n == ratios[row.ratio] and int(result["test_n"]) == row.n
        assert abs(float(row.accuracy) - result["test"]["accuracy"]) < 1e-12
        assert abs(float(row.macro_f1) - result["test"]["macro_f1"]) < 1e-12
        assert abs(float(row.auroc) - result["test"]["auroc"]) < 1e-12
        checked += 1
    assert checked == 85
    audit = {
        "state": "complete", "new_runs": 85, "reference_runs": 5,
        "axes": {"hidden_dimension": 30, "learning_rate": 45, "training_set_ratio": 10},
        "per_seed_rows": int(len(per)), "summary_points": int(len(summary)),
        "all_early_stop": bool(per["early_stop"].all()), "all_finite": bool(per[["accuracy", "macro_f1", "auroc"]].notna().all().all()),
        "ratio_test_n": ratios,
        "files_sha256": {
            "E11_original_per_seed.csv": sha256(results / "E11_original_per_seed.csv"),
            "E11_original_sensitivity_summary.csv": sha256(results / "E11_original_sensitivity_summary.csv"),
        },
        "schema": "original-data E11, hidden64/lr0.005/ratio70 reference, seeds0-4",
    }
    (results / "E11_original_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("E11_ORIGINAL_AUDIT_OK", json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
