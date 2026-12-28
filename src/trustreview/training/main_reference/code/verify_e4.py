#!/usr/bin/env python
"""Independent acceptance checks over the downloaded E4 runs and statistical tables."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

E4 = Path(__file__).resolve().parents[1]
ROOT = E4.parents[2]
EXPECTED_ARMS = {"e4_m4_3t": "M4|3t", "e4_m4_2t_writes": "M4|2t+writes"}
METRICS = ["macro_f1", "accuracy", "auroc"]
CONTRASTS = ["total", "add", "extra", "feature"]


def main():
    summary = json.loads((E4 / "results/E4_summary.json").read_text(encoding="utf-8"))
    rows = summary["contrasts"]
    assert len(rows) == 12
    assert summary["family_size"] == 12 and summary["holm_m"] == 12
    assert len({(r["contrast"], r["metric"]) for r in rows}) == 12
    assert {r["contrast"] for r in rows} == set(CONTRASTS)
    weights = np.load(E4.parent / "E2/results/bootstrap_test_weights.npz", allow_pickle=False)
    assert weights["weights"].shape == (1000, 2067)
    d = np.load(E4 / "results/E4_bootstrap_values.npz", allow_pickle=False)
    assert sorted(d.files) == sorted(c + "__" + m for c in CONTRASTS for m in METRICS)
    assert all(d[k].shape == (1000,) and np.isfinite(d[k]).all() for k in d.files)
    per = pd.read_csv(E4 / "results/E4_per_seed.csv")
    assert set(per["group"]) == {"M4|3t", "M4|2t+writes", "M4|2t", "M0|2t", "M0|3t"}
    assert set(per.loc[per.group.isin(["M4|3t", "M4|2t+writes"]), "seed"]) == {0, 1, 2, 3, 4}
    for r in rows:
        c, m = r["contrast"], r["metric"]
        db = d[c + "__" + m]
        lo, hi = np.quantile(db, [0.025, 0.975])
        assert abs(lo - r["ci_low"]) < 1e-12 and abs(hi - r["ci_high"]) < 1e-12
        npos = int(np.sum(db > 0))
        praw = 2.0 * min(npos, len(db) - npos) / len(db)
        assert abs(praw - r["p_raw_two_sided"]) < 1e-15
        assert r["p_holm_m12"] >= r["p_raw_two_sided"] - 1e-15
        if r["ci_low"] > 0.01 and r["p_holm_m12"] < 0.05:
            want = 'The former is superior'
        elif r["ci_high"] < -0.01 and r["p_holm_m12"] < 0.05:
            want = 'The latter is superior'
        elif r["ci_low"] > -0.01 and r["ci_high"] < 0.01:
            want = 'equivalent'
        else:
            want = 'Uncertain'
        assert r["verdict"] == want
        assert r["n_seed_pairs"] == 5 and r["n_boot_valid"] == 1000
    with (E4 / "results/E4_confirmatory_12.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 12
    # Check there are exactly five unique fresh seeds per new arm and audit their source files.
    expected_m4 = json.loads((E4 / "results/E4_reuse_audit.json").read_text(encoding="utf-8"))
    assert expected_m4["all_passed"] and expected_m4["n_checks"] == 713
    for ds, label in EXPECTED_ARMS.items():
        dirs = sorted((E4 / "runs/prod" / ds).glob("seed_*"))
        assert [p.name for p in dirs] == ["seed_{}".format(i) for i in range(5)]
        for sdir in dirs:
            seed = int(sdir.name.split("_")[1])
            a = json.loads((sdir / "run_args.json").read_text(encoding="utf-8"))
            assert a["dataset"] == ds and a["seed"] == seed and a["n_epochs"] == 500 and a["patience"] == 50
            assert a["edge_feature"] == "none" and a["edge_weight"] == "ones" and a["residual"] is True
            assert a["hidden_dim"] == 64 and a["lr"] == 0.005 and a["batch_size"] == 128
            for key in ("result.txt", "run_args.json", "provenance.json", "checkpoint.pt", "test_predictions.npz"):
                assert (sdir / key).is_file() and (sdir / key).stat().st_size > 0
            z = np.load(sdir / "test_predictions.npz", allow_pickle=False)
            assert z["node_id"].shape == (2067,) and z["prob"].shape == (2067, 2)
            assert np.isfinite(z["prob"]).all() and z["target_ntype"].item() == "review"
    report = {"passed": True, "checks": [
        "12 unique contrast-metric rows, one Holm m=12 family",
        "all 12 bootstrap vectors reproduce CI, raw p and verdict",
        "five seeds only for each new arm and complete downloaded artifacts",
        "frozen reuse audit passed 713 checks",
        "all new test predictions finite with 2067 rows",
    ], "errors": []}
    (E4 / "results/E4_final_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E4_FINAL_AUDIT_PASSED")


if __name__ == "__main__":
    main()
