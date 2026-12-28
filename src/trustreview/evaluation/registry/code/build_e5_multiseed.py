#!/usr/bin/env python3
import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

E5 = Path(__file__).resolve().parents[1]
PAPER = E5.parent
REPO = PAPER.parents[1]
RESULTS = E5 / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
TZ = timezone(timedelta(hours=8))
METRICS = ["macro_f1", "accuracy", "auroc"]

_SHA_CACHE = {}


def sha256(path):
    key = str(Path(path).resolve())
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def rel(path):
    return Path(path).resolve().relative_to(REPO.resolve()).as_posix()


def iso_mtime(path):
    return datetime.fromtimestamp(Path(path).stat().st_mtime, TZ).isoformat(timespec="seconds")


def local_iso(value):
    dt = datetime.fromisoformat(str(value))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TZ)
    return dt.astimezone(TZ).isoformat(timespec="seconds")


def boolstr(x):
    return "true" if bool(x) else "false"


def write_csv(name, rows, fields):
    path = RESULTS / name
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def stats(rows):
    out = {}
    for m in METRICS:
        vals = np.asarray([float(r[m]) for r in rows], dtype=np.float64)
        out[m + "_mean"] = float(vals.mean())
        out[m + "_sample_std"] = float(vals.std(ddof=1))
    return out


PER_SEED_FIELDS = [
    "method_id", "method_display_name", "source_experiment", "evidence_role", "method_type",
    "is_trainable", "has_training_randomness", "n_seed_expected", "seed", "macro_f1", "accuracy", "auroc",
    "decision_rule", "threshold", "threshold_type", "threshold_source",
    "generated_at", "generated_at_source", "generated_at_type", "run_started_at", "run_started_at_source",
    "source_file", "source_file_sha256", "evaluation_rows", "source_locator",
    "prediction_file", "prediction_sha256",
]


def trainable_row(method_id, display, source_experiment, evidence_role, n_expected, seed, metrics,
                  generated_at, generated_at_source, generated_at_type, run_started_at, run_started_at_source,
                  source_file, source_locator, prediction_file, prediction_sha, n_test):
    return {
        "method_id": method_id, "method_display_name": display, "source_experiment": source_experiment,
        "evidence_role": evidence_role,
        "method_type": "new_trainable" if evidence_role == "new_trainable" else "existing_multiseed_reference",
        "is_trainable": "true", "has_training_randomness": "true", "n_seed_expected": int(n_expected),
        "seed": int(seed), "macro_f1": float(metrics["macro_f1"]), "accuracy": float(metrics["accuracy"]),
        "auroc": float(metrics["auroc"]), "decision_rule": "argmax", "threshold": 0.5,
        "threshold_type": "argmax_equivalent_probability_boundary", "threshold_source": "model_output_argmax_no_tuning",
        "generated_at": generated_at, "generated_at_source": generated_at_source, "generated_at_type": generated_at_type,
        "run_started_at": run_started_at, "run_started_at_source": run_started_at_source,
        "source_file": source_file, "source_file_sha256": sha256(REPO / source_file),
        "evaluation_rows": int(n_test), "source_locator": source_locator,
        "prediction_file": prediction_file, "prediction_sha256": prediction_sha,
    }


def build_per_seed():
    rows = []
    e1_path = PAPER / "E1/results/test_metrics_per_seed.csv"
    e1 = pd.read_csv(e1_path)
    e1_meta = {
        "deberta_v3_large": ("e1_deberta_v3_large", "DeBERTa-v3-large"),
        "roberta_large": ("e1_roberta_large", "RoBERTa-large"),
    }
    assert len(e1) == 10 and set(e1.model) == set(e1_meta)
    for _, r in e1.iterrows():
        model = str(r["model"])
        seed = int(r["seed"])
        mid, display = e1_meta[model]
        assert int(r["n_test"]) == 2067
        pred_path = PAPER / "E1/results/test_predictions" / "{}__seed-{}.csv".format(model, seed)
        assert sha256(pred_path) == str(r["test_predictions_sha256"])
        log_path = PAPER / "E1/logs" / "test_{}_seed{}.log".format(model, seed)
        assert log_path.exists()
        rows.append(trainable_row(
            mid, display, "E1", "new_trainable", 5, seed,
            {"macro_f1": r["macro_f1"], "accuracy": r["accuracy"], "auroc": r["auroc"]},
            iso_mtime(log_path), rel(log_path) + " mtime", "source_log_mtime_second_resolution",
            "", "not_recorded_in_archive", rel(e1_path), "model={}|seed={}".format(model, seed),
            rel(pred_path), sha256(pred_path), int(r["n_test"]),
        ))

    e4_path = PAPER / "E4/results/E4_per_seed.csv"
    e4 = pd.read_csv(e4_path)
    e4_new = {"M4|3t": ("e4_m4_3t", "M4|3t"), "M4|2t+writes": ("e4_m4_2t_writes", "M4|2t+writes")}
    for group, (mid, display) in e4_new.items():
        sub = e4[e4.group == group].sort_values("seed")
        assert len(sub) == 5 and list(sub.seed.astype(int)) == [0, 1, 2, 3, 4]
        for _, r in sub.iterrows():
            seed = int(r["seed"])
            run_dir = PAPER / "E4/runs/prod" / mid / "seed_{}".format(seed)
            prov_path = run_dir / "provenance.json"
            log_path = PAPER / "E4/logs/train" / (
                "m4_3t_s{}.log".format(seed) if group == "M4|3t" else "m4_2t_writes_s{}.log".format(seed)
            )
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            pred_path = run_dir / "test_predictions.npz"
            rows.append(trainable_row(
                mid, display, "E4", "new_trainable", 5, seed,
                {"macro_f1": r["macro_f1"], "accuracy": r["accuracy"], "auroc": r["auroc"]},
                iso_mtime(log_path), rel(log_path) + " mtime", "source_log_mtime_second_resolution",
                local_iso(prov["created_at"]), rel(prov_path) + "#created_at",
                rel(e4_path), "group={}|seed={}".format(group, seed), rel(pred_path), sha256(pred_path), 2067,
            ))

    t21_path = REPO / "Full Experiments/results/t21_main_table.json"
    t21 = json.loads(t21_path.read_text(encoding="utf-8"))
    tsv_path = REPO / 'Full Experiments/results/T7.4-run Summary Table.tsv'
    tsv = pd.read_csv(tsv_path, sep="\t")
    tsv_idx = tsv.set_index("dir", drop=False)
    assert not tsv_idx.index.duplicated().any()
    proj = REPO / "Full Experiments/server_archive/trustreview/proj"
    orig_map = {"M0": "ref_full_m0", "M1": "ref_full_m1", "M2": "ref_full_m2", "M3": "ref_full_m3",
                "M4": "ref_full_m4", "M5": "ref_full_m5", "M6": "ref_full_m6", "M7": "ref_full_m7"}
    assert set(orig_map) == set(t21["per_run"])
    for group in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
        sub = t21["per_run"][group]
        n_expected = int(t21["summary"][group]["n_seeds"])
        assert len(sub) == n_expected and sorted(int(r["seed"]) for r in sub) == list(range(n_expected))
        for r in sub:
            seed = int(r["seed"])
            run_dir = proj / r["dir"]
            pred_path = run_dir / "test_predictions.npz"
            start = tsv_idx.loc[r["dir"], "created_at"]
            assert not pd.isna(start)
            rows.append(trainable_row(
                orig_map[group], group, "Full Experiments", "existing_multiseed_reference", n_expected, seed,
                {"macro_f1": r["argmax"]["macro_f1"], "accuracy": r["argmax"]["acc"], "auroc": r["argmax"]["auroc"]},
                "", "not_recorded_in_archive", "not_recorded_in_archive",
                local_iso(start), rel(tsv_path) + ":created_at|dir=" + r["dir"],
                rel(t21_path), "per_run[{}]|dir={}|seed={}".format(group, r["dir"], seed),
                rel(pred_path), sha256(pred_path), int(r["n_test"]),
            ))

    audit_path = PAPER / "E4/results/E4_reuse_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert len(audit["assets"]["M0_3t"]) == 5
    for seed in range(5):
        asset = audit["assets"]["M0_3t"][str(seed)]
        metrics = audit["metrics"]["M0_3t"][str(seed)]
        pred_path = Path(asset["test_predictions"])
        assert sha256(pred_path) == asset["test_predictions_sha256"]
        run_dir = Path(asset["run_dir"])
        dir_key = run_dir.relative_to(proj).as_posix()
        assert dir_key in tsv_idx.index
        start = tsv_idx.loc[dir_key, "created_at"]
        sub = e4[(e4.group == "M0|3t") & (e4.seed == seed)]
        assert len(sub) == 1
        for m in METRICS:
            assert abs(float(sub.iloc[0][m]) - float(metrics[m])) <= 1e-15
        rows.append(trainable_row(
            "ref_m0_3t", "M0|3t", "E4 reuse audit (all_3type_paper)", "existing_multiseed_reference", 5, seed,
            metrics, "", "not_recorded_in_archive", "not_recorded_in_archive",
            local_iso(start), rel(tsv_path) + ":created_at|dir=" + dir_key,
            rel(audit_path), "metrics.M0_3t[{}]|run_dir={}".format(seed, dir_key),
            rel(pred_path), sha256(pred_path), 2067,
        ))

    assert len(rows) == 100
    return rows


def build_summary(rows):
    fields = ["summary_id", "method_id", "method_display_name", "source_experiment", "evidence_role",
              "summary_view", "derived_from", "seed_subset", "seed_list", "n_seeds",
              "macro_f1_mean", "macro_f1_sample_std", "accuracy_mean", "accuracy_sample_std",
              "auroc_mean", "auroc_sample_std", "new_method_completion_eligible"]
    grouped = {}
    order = []
    for row in rows:
        mid = row["method_id"]
        if mid not in grouped:
            grouped[mid] = []
            order.append(mid)
        grouped[mid].append(row)
    out = []
    for mid in order:
        rr = sorted(grouped[mid], key=lambda x: x["seed"])
        seeds = [int(x["seed"]) for x in rr]
        first = rr[0]
        s = stats(rr)
        out.append({
            "summary_id": mid, "method_id": mid, "method_display_name": first["method_display_name"],
            "source_experiment": first["source_experiment"], "evidence_role": first["evidence_role"],
            "summary_view": "full_reported_seed_set", "derived_from": "",
            "seed_subset": "{}-{}".format(min(seeds), max(seeds)), "seed_list": ",".join(str(x) for x in seeds),
            "n_seeds": len(seeds), **s,
            "new_method_completion_eligible": boolstr(first["evidence_role"] == "new_trainable"),
        })
    assert all(out[i]["seed_subset"] in ("0-4", "0-9") for i in range(len(out)))

    m4 = sorted([r for r in rows if r["method_id"] == "ref_full_m4" and int(r["seed"]) <= 4], key=lambda x: x["seed"])
    assert len(m4) == 5
    out.append({
        "summary_id": "ref_full_m4__paired_seed0_4", "method_id": "ref_full_m4",
        "method_display_name": m4[0]["method_display_name"], "source_experiment": m4[0]["source_experiment"],
        "evidence_role": m4[0]["evidence_role"], "summary_view": "paired_reference_subset",
        "derived_from": "ref_full_m4", "seed_subset": "0-4", "seed_list": "0,1,2,3,4",
        "n_seeds": 5, **stats(m4), "new_method_completion_eligible": "false",
    })
    return out, fields


def build_crosswalk(rows):
    t21 = json.loads((REPO / "Full Experiments/results/t21_main_table.json").read_text(encoding="utf-8"))
    e4 = pd.read_csv(PAPER / "E4/results/E4_per_seed.csv")
    audit = json.loads((PAPER / "E4/results/E4_reuse_audit.json").read_text(encoding="utf-8"))
    e4_main = pd.read_csv(PAPER / "E4/results/E4_main_table.csv")
    out = []
    for e4grp, origgrp, mid in [("M4|2t", "M4", "ref_full_m4"), ("M0|2t", "M0", "ref_full_m0")]:
        d = 0.0
        for r in t21["per_run"][origgrp]:
            s = int(r["seed"])
            er = e4[(e4.group == e4grp) & (e4.seed == s)].iloc[0]
            for m in METRICS:
                d = max(d, abs(float(er[m]) - float(r["argmax"]["acc" if m == "accuracy" else m])))
        out.append({"crosswalk_id": "full_{}__{}".format(mid, e4grp), "e5_method_id": mid,
                    "e4_reference_label": e4grp, "source_group": origgrp,
                    "relationship": "identical underlying runs", "n_runs_compared": len(t21["per_run"][origgrp]),
                    "max_abs_metric_difference": d,
                    "note": "E4 reuses the original M4/M0 runs; register once, no duplicate method rows"})
    d = 0.0
    for s in range(5):
        ar = audit["metrics"]["M0_3t"][str(s)]
        er = e4[(e4.group == "M0|3t") & (e4.seed == s)].iloc[0]
        for m in METRICS:
            d = max(d, abs(float(er[m]) - float(ar[m])))
    out.append({"crosswalk_id": "ref_m0_3t", "e5_method_id": "ref_m0_3t", "e4_reference_label": "M0|3t",
                "source_group": "M0|3t", "relationship": "E4-reused three-type baseline",
                "n_runs_compared": 5, "max_abs_metric_difference": d,
                "note": "Separate five-seed all_3type_paper baseline, not one of t21 M0-M7 all_2type_paper groups"})
    # Compare the paired subset summary view with E4's published paired-reference row.
    e4_m4 = e4[(e4.group == "M4|2t") & (e4.seed < 5)]
    pub = e4_main[(e4_main.group == "M4|2t") & (e4_main.n == 5)].iloc[0]
    d = 0.0
    for m in METRICS:
        d = max(d, abs(float(e4_m4[m].mean()) - float(pub[m + "_mean"])), abs(float(e4_m4[m].std(ddof=1)) - float(pub[m + "_sd"])))
    out.append({"crosswalk_id": "ref_full_m4__paired_seed0_4", "e5_method_id": "ref_full_m4",
                "e4_reference_label": "M4|2t seed 0-4", "source_group": "M4",
                "relationship": "paired subset view of ref_full_m4", "n_runs_compared": 5,
                "max_abs_metric_difference": d,
                "note": "Derived summary view only; no duplicate per-seed rows and not a new method"})
    fields = ["crosswalk_id", "e5_method_id", "e4_reference_label", "source_group", "relationship",
              "n_runs_compared", "max_abs_metric_difference", "note"]
    return out, fields


def build_frozen():
    # E2 AlignScore-large
    e2_repro = json.loads((PAPER / "E2/results/reproducibility_alignscore.json").read_text(encoding="utf-8"))
    e2_lock = json.loads((PAPER / "E2/results/thresholds_lock.json").read_text(encoding="utf-8"))
    e2_score_files = {
        ("validation", "primary"): "E2/scores/alignscore_validation.csv",
        ("test", "primary"): "E2/scores/alignscore_test.csv",
        ("validation", "repeat2"): "E2/scores/alignscore_validation_repeat2.csv",
        ("test", "repeat2"): "E2/scores/alignscore_test_repeat2.csv",
    }
    methods = {}

    def add_local(mid, display, threshold, threshold_source, metrics_by, source_repro, source_file, score_names):
        methods[mid] = {
            "method_id": mid, "method_display_name": display, "source_experiment": "E2/E3 reuse" if mid == "frozen_alignscore_large" else "E3",
            "method_type": "deterministic_frozen", "threshold": float(threshold), "threshold_source": threshold_source,
            "stability_check": "exact_match", "metrics_source": source_file,
            "max_abs_score_diff_kind": "fake_score", "max_abs_score_diff_validation": 0.0, "max_abs_score_diff_test": 0.0,
            "prediction_flips_validation": 0, "prediction_flips_test": 0,
            "metrics_by": metrics_by, "stability_source": source_repro, "score_names": score_names,
        }

    align_metrics = {}
    for split in ("validation", "test"):
        align_metrics[(split, "primary")] = e2_repro[split]["metrics_first"]
        align_metrics[(split, "repeat2")] = e2_repro[split]["metrics_repeat2"]
    add_local("frozen_alignscore_large", "AlignScore-large", e2_lock["threshold"],
              'paper_revision/E2/results/thresholds_lock.json#threshold', align_metrics,
              'paper_revision/E2/results/reproducibility_alignscore.json', 'paper_revision/E2/results/reproducibility_alignscore.json',
              e2_score_files)
    for split in ("validation", "test"):
        rr = e2_repro[split]
        assert rr["max_abs_fake_score_diff"] == 0.0 and rr["prediction_flips_at_locked_threshold"] == 0

    e3_repro = json.loads((PAPER / "E3/results/E3_reproducibility_summary.json").read_text(encoding="utf-8"))
    e3_lock = json.loads((PAPER / "E3/results/thresholds_lock.json").read_text(encoding="utf-8"))
    e3_map = [
        ("Cosine-full", "frozen_cosine_full", "cosine_full", "cosine", "Cosine-full"),
        ("Cosine-single-window", "frozen_cosine_single_window", "cosine_single", "cosine", "Cosine-single-window"),
        ("NLI-sentence-mean", "frozen_nli_sentence_mean", "nli_sentence", "nli", "NLI-sentence-mean"),
        ("NLI-single-window", "frozen_nli_single_window", "nli_single", "nli", "NLI-single-window"),
    ]
    for name, mid, prefix, family, key in e3_map:
        metrics_by = {}
        for split in ("validation", "test"):
            v = e3_repro[family]["variants"][key][split]
            metrics_by[(split, "primary")] = v["metrics_first"]
            metrics_by[(split, "repeat2")] = v["metrics_repeat2"]
            assert v["max_abs_fake_score_diff"] == 0.0 and v["prediction_flips_at_locked_threshold"] == 0
            assert v["metrics_equal_exact"] is True
        score_names = {
            ("validation", "primary"): "E3/scores/{}_validation.csv".format(prefix),
            ("test", "primary"): "E3/scores/{}_test.csv".format(prefix),
            ("validation", "repeat2"): "E3/scores/{}_validation_repeat2.csv".format(prefix),
            ("test", "repeat2"): "E3/scores/{}_test_repeat2.csv".format(prefix),
        }
        add_local(mid, name, e3_lock["methods"][name]["threshold"],
                  'paper_revision/E3/results/thresholds_lock.json#methods.{}'.format(name), metrics_by,
                  'paper_revision/E3/results/E3_reproducibility_summary.json',
                  'paper_revision/E3/results/E3_reproducibility_summary.json', score_names)

    dove_summary = json.loads((PAPER / "E2/results/dovescore_evaluation_summary.json").read_text(encoding="utf-8"))
    dove_repro = json.loads((PAPER / "E2/results/dovescore_reproducibility.json").read_text(encoding="utf-8"))
    dove_lock = json.loads((PAPER / "E2/results/dovescore_thresholds_lock.json").read_text(encoding="utf-8"))
    dove_prov = json.loads((PAPER / "E2/results/dovescore_provenance.json").read_text(encoding="utf-8"))
    metrics_by = {}
    for split in ("validation", "test"):
        metrics_by[(split, "primary")] = dove_repro["splits"][split]["primary_metrics"]
        metrics_by[(split, "repeat2")] = dove_repro["splits"][split]["repeat2_metrics"]
    methods["frozen_dovescore_deepseek"] = {
        "method_id": "frozen_dovescore_deepseek", "method_display_name": "DoveScore (DeepSeek-V4.1-Flash-1214 API backend)",
        "source_experiment": "E2", "method_type": "frozen_api_scorer", "threshold": dove_lock["threshold"],
        "threshold_source": 'paper_revision/E2/results/dovescore_thresholds_lock.json#threshold',
        "stability_check": dove_repro["stability_check"],
        "metrics_source": 'paper_revision/E2/results/dovescore_reproducibility.json',
        "max_abs_score_diff_kind": "total_score",
        "max_abs_score_diff_validation": dove_repro["splits"]["validation"]["max_abs_diff"]["total_score"],
        "max_abs_score_diff_test": dove_repro["splits"]["test"]["max_abs_diff"]["total_score"],
        "prediction_flips_validation": dove_repro["splits"]["validation"]["prediction_flips_at_locked_threshold"],
        "prediction_flips_test": dove_repro["splits"]["test"]["prediction_flips_at_locked_threshold"],
        "metrics_by": metrics_by, "stability_source": 'paper_revision/E2/results/dovescore_reproducibility.json',
        "score_names": None, "provenance": dove_prov,
    }

    detail_rows = []
    for mid in ["frozen_alignscore_large", "frozen_cosine_full", "frozen_cosine_single_window",
                "frozen_nli_sentence_mean", "frozen_nli_single_window", "frozen_dovescore_deepseek"]:
        m = methods[mid]
        for split in ("validation", "test"):
            for run in ("primary", "repeat2"):
                met = m["metrics_by"][(split, run)]
                if m["score_names"] is not None:
                    spath = PAPER / m["score_names"][(split, run)]
                    assert spath.exists()
                    ts = iso_mtime(spath)
                    row = {"generated_at_start": ts, "generated_at_end": ts,
                           "generated_at_source": rel(spath) + " mtime",
                           "generated_at_type": "source_artifact_mtime_second_resolution",
                           "score_file": rel(spath), "score_file_sha256": sha256(spath)}
                else:
                    p = m["provenance"]["passes"]["{}_{}".format(split, run)]
                    assert p["n"] == (2051 if split == "validation" else 2067)
                    row = {"generated_at_start": p["first_generated_at"], "generated_at_end": p["last_generated_at"],
                           "generated_at_source": 'paper_revision/E2/results/dovescore_provenance.json#passes.{}_{}'.format(split, run),
                           "generated_at_type": "source_row_generated_at_range_from_provenance",
                           "score_file": 'paper_revision/E2/' + p["path"], "score_file_sha256": p["sha256"]}
                detail_rows.append({
                    "method_id": mid, "method_display_name": m["method_display_name"], "method_type": m["method_type"],
                    "split": split, "run": run, "n": 2051 if split == "validation" else 2067,
                    "macro_f1": float(met["macro_f1"]), "accuracy": float(met["accuracy"]), "auroc": float(met["auroc"]),
                    "threshold": m["threshold"], **row, "metrics_source": m["metrics_source"],
                })
    detail_fields = ["method_id", "method_display_name", "method_type", "split", "run", "n",
                     "macro_f1", "accuracy", "auroc", "threshold", "generated_at_start", "generated_at_end",
                     "generated_at_source", "generated_at_type", "score_file", "score_file_sha256", "metrics_source"]
    return methods, detail_rows, detail_fields


REGISTER_FIELDS = [
    "method_id", "method_display_name", "source_experiment", "evidence_role", "method_type",
    "is_trainable", "has_training_randomness", "n_training_seeds", "n_eval_repeats", "seed_variance_applicable",
    "decision_rule", "threshold", "threshold_type", "threshold_source", "n_validation", "n_test",
    "primary_validation_macro_f1", "primary_validation_accuracy", "primary_validation_auroc",
    "primary_test_macro_f1", "primary_test_accuracy", "primary_test_auroc",
    "repeat2_validation_macro_f1", "repeat2_validation_accuracy", "repeat2_validation_auroc",
    "repeat2_test_macro_f1", "repeat2_test_accuracy", "repeat2_test_auroc",
    "stability_check", "max_abs_score_diff_kind", "max_abs_score_diff_validation", "max_abs_score_diff_test",
    "prediction_flips_validation", "prediction_flips_test",
    "primary_validation_generated_at", "primary_test_generated_at", "repeat2_validation_generated_at", "repeat2_test_generated_at",
    "metrics_source_file", "stability_source_file", "generated_at_detail_file",
]


def build_register(summary_rows, methods, detail_rows):
    out = []
    for s in summary_rows:
        if s["summary_view"] != "full_reported_seed_set":
            continue
        od = {
            "method_id": s["method_id"], "method_display_name": s["method_display_name"],
            "source_experiment": s["source_experiment"], "evidence_role": s["evidence_role"],
            "method_type": "new_trainable" if s["evidence_role"] == "new_trainable" else "existing_multiseed_reference",
            "is_trainable": "true", "has_training_randomness": "true", "n_training_seeds": s["n_seeds"],
            "n_eval_repeats": "", "seed_variance_applicable": "true",
            "decision_rule": "argmax", "threshold": 0.5, "threshold_type": "argmax_equivalent_probability_boundary",
            "threshold_source": "model_output_argmax_no_tuning", "n_validation": 2051, "n_test": 2067,
            "primary_validation_macro_f1": "", "primary_validation_accuracy": "", "primary_validation_auroc": "",
            "primary_test_macro_f1": "", "primary_test_accuracy": "", "primary_test_auroc": "",
            "repeat2_validation_macro_f1": "", "repeat2_validation_accuracy": "", "repeat2_validation_auroc": "",
            "repeat2_test_macro_f1": "", "repeat2_test_accuracy": "", "repeat2_test_auroc": "",
            "stability_check": "", "max_abs_score_diff_kind": "", "max_abs_score_diff_validation": "", "max_abs_score_diff_test": "",
            "prediction_flips_validation": "", "prediction_flips_test": "",
            "primary_validation_generated_at": "", "primary_test_generated_at": "", "repeat2_validation_generated_at": "", "repeat2_test_generated_at": "",
            "metrics_source_file": "", "stability_source_file": "", "generated_at_detail_file": 'paper_revision/E5/results/E5_multiseed_per_seed.csv',
        }
        out.append(od)
    for mid in ["frozen_alignscore_large", "frozen_cosine_full", "frozen_cosine_single_window",
                "frozen_nli_sentence_mean", "frozen_nli_single_window", "frozen_dovescore_deepseek"]:
        m = methods[mid]
        detail = {}
        for d in detail_rows:
            if d["method_id"] == mid:
                detail[(d["split"], d["run"])] = d
        od = {
            "method_id": mid, "method_display_name": m["method_display_name"], "source_experiment": m["source_experiment"],
            "evidence_role": "frozen_scoring", "method_type": m["method_type"],
            "is_trainable": "false", "has_training_randomness": "false", "n_training_seeds": 0,
            "n_eval_repeats": 2, "seed_variance_applicable": "false",
            "decision_rule": "score_meets_locked_threshold", "threshold": m["threshold"],
            "threshold_type": "validation_locked_score_threshold", "threshold_source": m["threshold_source"],
            "n_validation": 2051, "n_test": 2067,
            "stability_check": m["stability_check"], "max_abs_score_diff_kind": m["max_abs_score_diff_kind"],
            "max_abs_score_diff_validation": m["max_abs_score_diff_validation"], "max_abs_score_diff_test": m["max_abs_score_diff_test"],
            "prediction_flips_validation": m["prediction_flips_validation"], "prediction_flips_test": m["prediction_flips_test"],
            "metrics_source_file": m["metrics_source"], "stability_source_file": m["stability_source"],
            "generated_at_detail_file": 'paper_revision/E5/results/E5_frozen_evaluation_runs.csv',
        }
        for split in ("validation", "test"):
            for run in ("primary", "repeat2"):
                met = method_metrics = detail[(split, run)]
                od["{}_{}_macro_f1".format(run, split)] = met["macro_f1"]
                od["{}_{}_accuracy".format(run, split)] = met["accuracy"]
                od["{}_{}_auroc".format(run, split)] = met["auroc"]
        od["primary_validation_generated_at"] = detail[("validation", "primary")]["generated_at_end"]
        od["primary_test_generated_at"] = detail[("test", "primary")]["generated_at_end"]
        od["repeat2_validation_generated_at"] = detail[("validation", "repeat2")]["generated_at_end"]
        od["repeat2_test_generated_at"] = detail[("test", "repeat2")]["generated_at_end"]
        out.append(od)
    assert len(out) == 19
    return out


def main():
    rows = build_per_seed()
    write_csv("E5_multiseed_per_seed.csv", rows, PER_SEED_FIELDS)
    summ, fields = build_summary(rows)
    write_csv("E5_multiseed_summary.csv", summ, fields)
    cross, cf = build_crosswalk(rows)
    write_csv("E5_reference_crosswalk.csv", cross, cf)
    methods, detail, df = build_frozen()
    write_csv("E5_frozen_evaluation_runs.csv", detail, df)
    reg = build_register(summ, methods, detail)
    write_csv("E5_evaluation_register.csv", reg, REGISTER_FIELDS)
    print("WROTE E5 tables", len(rows), len(summ), len(cross), len(detail), len(reg))


if __name__ == "__main__":
    main()
