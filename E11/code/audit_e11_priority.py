#!/usr/bin/env python3
# Independent checks on the E11 priority sensitivity tables.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ["accuracy", "macro_f1", "micro_f1", "auroc", "precision", "recall", "fpr"]
EXPECTED = {
    "reference": ["E8_B_64_0.005_70_15_15"],
    "hidden_dimension": ["96", "150", "200", "256"],
    "learning_rate": ["0.001", "0.003", "0.006", "0.007", "0.01"],
    "training_set_ratio": ["60_20_20", "80_10_10"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e11-root", default=str(Path(__file__).resolve().parents[1]))
    args = ap.parse_args()
    root = Path(args.e11_root)
    results = root / "results"
    per = pd.read_csv(results / "E11_sensitivity_per_seed.csv")
    summary = pd.read_csv(results / "E11_sensitivity_summary.csv")
    assert len(per) == 60 and len(summary) == 12
    assert not per.duplicated(["axis", "value", "seed"]).any()
    per_keys = set(zip(per.axis, per.value.astype(str)))
    expected_keys = {(a, v) for a, vs in EXPECTED.items() for v in vs}
    assert per_keys == expected_keys == set(zip(summary.axis, summary.value.astype(str)))
    assert per.groupby(["axis", "value"]).size().eq(5).all()
    assert set(per.seed.unique()) == {0, 1, 2, 3, 4}
    assert np.isfinite(per[METRICS].to_numpy(float)).all()
    assert np.isfinite(summary[[m + s for m in METRICS for s in ("_mean", "_sd")]].to_numpy(float)).all()
    for r in summary.itertuples(index=False):
        g = per[(per.axis == r.axis) & (per.value.astype(str) == str(r.value))].sort_values("seed")
        assert len(g) == 5 and g.seed.tolist() == [0, 1, 2, 3, 4]
        for m in METRICS:
            assert abs(float(getattr(r, m + "_mean")) - float(g[m].mean())) < 1e-12, (r.axis, r.value, m)
            assert abs(float(getattr(r, m + "_sd")) - float(g[m].std(ddof=1))) < 1e-12, (r.axis, r.value, m)
        assert g.n.nunique() == 1 and g.n_pos.nunique() == 1 and g.n_neg.nunique() == 1
        assert int(r.n) == int(g.n.iloc[0]) == int(g.n_pos.iloc[0]) + int(g.n_neg.iloc[0])
    expected_n = {"reference": 58, "hidden_dimension": 58, "learning_rate": 58,
                  "training_set_ratio": 58}
    for r in summary.itertuples(index=False):
        if r.axis == "training_set_ratio":
            expected_n["training_set_ratio"] = 76 if r.value == "60_20_20" else 39
        assert int(r.n) == expected_n[r.axis], (r.axis, r.value, r.n)
    ref = summary[summary.axis == "reference"].iloc[0]
    reference_matches_e8_report = (
        round(float(ref.accuracy_mean), 4) == 0.5759 and
        round(float(ref.macro_f1_mean), 4) == 0.4828 and
        round(float(ref.auroc_mean), 4) == 0.4545)
    assert reference_matches_e8_report
    # Deferred points must not appear in the priority evaluation.
    for axis, value in [("hidden_dimension", "32"), ("hidden_dimension", "128"),
                        ("learning_rate", "0.002"), ("learning_rate", "0.004"),
                        ("learning_rate", "0.008"), ("learning_rate", "0.009")]:
        assert not ((per.axis == axis) & (per.value.astype(str) == value)).any()
    audit = {
        "priority_new_runs": 55, "reused_e8_reference_runs": 5,
        "per_seed_rows": int(len(per)), "summary_points": int(len(summary)),
        "axis_points": {a: len(v) for a, v in EXPECTED.items()},
        "reference_reused_matches_e8_report_four_decimals": bool(reference_matches_e8_report),
        "mean_and_sample_sd_recomputed_from_seed_rows": True,
        "all_seed_rows_have_same_test_n": True, "test_n_by_priority_point": {
            "hidden_dimension": 58, "learning_rate": 58,
            "reference": 58, "training_set_ratio": {"60_20_20": 76, "80_10_10": 39}},
        "deferred_not_in_priority": True,
        "finite": True,
    }
    with open(results / "E11_priority_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("E11_PRIORITY_AUDIT_OK", len(per), len(summary))


if __name__ == "__main__":
    main()
