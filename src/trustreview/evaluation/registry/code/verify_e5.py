#!/usr/bin/env python3
import csv
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

E5 = Path(__file__).resolve().parents[1]
PAPER = E5.parent
REPO = PAPER.parents[1]
RESULTS = E5 / "results"
TZ = timezone(timedelta(hours=8))
METRICS = ["macro_f1", "accuracy", "auroc"]


def archived_path(relpath):
    path = REPO / relpath
    if path.exists():
        return path
    if relpath.startswith('Paper revision/'):
        tail = relpath[len('Paper revision/'):]
        if tail in ('E5experiment_plan.md', 'E6experiment_plan.md'):
            tail = 'experiment_plan/' + tail
        path = REPO / 'Paper revision' / 'Stage 1' / tail
    return path


checks = []
errors = []


def check(name, condition, detail=None):
    if not condition:
        errors.append({"check": name, "detail": str(detail)[:500]})
    checks.append(name)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def close(a, b, tol=1e-12):
    return abs(float(a) - float(b)) <= tol


def read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def metric(y, pred, score):
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float(accuracy_score(y, pred)),
        "auroc": float(roc_auc_score(y, score)),
    }


def parse_local(s):
    return datetime.fromisoformat(s).astimezone(TZ)


def write_provenance(pers, det):
    source_paths = set()
    for r in pers:
        source_paths.add(r["source_file"])
        source_paths.add(r["prediction_file"])
    for r in det:
        source_paths.add(r["score_file"])
        source_paths.add(r["metrics_source"])
    source_paths.update(['paper_revision/E5experiment_plan.md', 'Paper revision/E1/results/E1_main_table.csv',
                         'paper_revision/E4/results/E4_main_table.csv', 'paper_revision/E4/results/E4_reuse_audit.json',
                         'paper_revision/E2/results/thresholds_lock.json', 'paper_revision/E2/results/reproducibility_alignscore.json',
                         'paper_revision/E2/results/dovescore_thresholds_lock.json', 'paper_revision/E2/results/dovescore_reproducibility.json',
                         'paper_revision/E2/results/dovescore_provenance.json', 'paper_revision/E2/results/dovescore_evaluation_summary.json',
                         'paper_revision/E3/results/thresholds_lock.json', 'paper_revision/E3/results/E3_reproducibility_summary.json',
                         'paper_revision/E3/results/E3_main_table.csv'])
    inputs = {}
    for relpath in sorted(source_paths):
        pp = archived_path(relpath)
        if not pp.exists():
            raise FileNotFoundError(relpath)
        inputs[relpath] = sha256(pp)
    outputs = {}
    for pp in sorted(RESULTS.glob("*")):
        if pp.is_file() and pp.name != "E5_provenance.json":
            outputs[str(pp.relative_to(REPO)).replace("\\", "/")] = {"sha256": sha256(pp), "bytes": pp.stat().st_size}
    for relpath in ['paper_revision/E5/README.md']:
        pp = archived_path(relpath)
        if pp.exists():
            outputs[relpath] = {"sha256": sha256(pp), "bytes": pp.stat().st_size}
    import sklearn
    prov = {
        "status": "complete",
        "ledger_generated_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "scope": {"new_trainable_methods": 4, "existing_multiseed_reference_methods": 9, "frozen_scoring_paths": 6,
                  "per_seed_rows": len(pers), "summary_rows": 14, "register_rows": 19, "frozen_detail_rows": len(det)},
        "inputs_sha256": inputs,
        "outputs_sha256": outputs,
        "code_sha256": {x: sha256(E5 / "code" / x) for x in ["build_e5_multiseed.py", "verify_e5.py"]},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "final_audit": {"path": 'paper_revision/E5/results/E5_final_audit.json', "passed": True, "n_checks": len(checks), "errors": len(errors)},
        "notes": ["No model training or new scoring was performed. All numbers are read or recomputed from archived E1-E4 artifacts.",
                  "Existing M0-M7 and M0_3t generated_at is null and explicitly marked not_recorded_in_archive. Only their run_started_at is sourced from T7.4 created_at.",
                  "M4|2t and M0|2t aliases are the same original M4/M0 runs and are not registered twice. The M4 seed0-4 paired summary is a derived view.",
                  "DoveScore repeat2 is an API operational repeat, not a training seed and not represented as exact_match."],
        "commands": ['D:\\Anaconda3\\envs\\trustreview\\python.exe paper_revision\\E5\\code\\build_e5_multiseed.py',
                     'D:\\Anaconda3\\envs\\trustreview\\python.exe paper_revision\\E5\\code\\verify_e5.py'],
    }
    (RESULTS / "E5_provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    pers = read_csv(RESULTS / "E5_multiseed_per_seed.csv")
    summ = read_csv(RESULTS / "E5_multiseed_summary.csv")
    reg = read_csv(RESULTS / "E5_evaluation_register.csv")
    det = read_csv(RESULTS / "E5_frozen_evaluation_runs.csv")
    cross = read_csv(RESULTS / "E5_reference_crosswalk.csv")

    # Coverage, identifiers and duplicate prevention.
    check("per-seed has exactly 100 rows", len(pers) == 100, len(pers))
    counts = Counter(r["method_id"] for r in pers)
    expected_new = {"e1_deberta_v3_large", "e1_roberta_large", "e4_m4_3t", "e4_m4_2t_writes"}
    expected_refs = {"ref_full_m0", "ref_full_m1", "ref_full_m2", "ref_full_m3", "ref_full_m4",
                     "ref_full_m5", "ref_full_m6", "ref_full_m7", "ref_m0_3t"}
    check("method ids are exactly four new plus nine references", set(counts) == expected_new | expected_refs, sorted(counts))
    for mid in sorted(counts):
        n = int(next(r["n_seed_expected"] for r in pers if r["method_id"] == mid))
        expected = 5 if mid in {"e1_deberta_v3_large", "e1_roberta_large", "e4_m4_3t", "e4_m4_2t_writes", "ref_full_m5", "ref_m0_3t"} else 10
        check("seed coverage " + mid, n == expected and sorted(int(r["seed"]) for r in pers if r["method_id"] == mid) == list(range(expected)))
    keys = [(r["method_id"], int(r["seed"])) for r in pers]
    check("per-seed keys unique", len(keys) == len(set(keys)))
    check("four core methods have complete seeds 0-4",
          {r["method_id"] for r in pers if r["evidence_role"] == "new_trainable"} == expected_new
          and counts["e1_deberta_v3_large"] == counts["e1_roberta_large"] == counts["e4_m4_3t"] == counts["e4_m4_2t_writes"] == 5)
    for r in pers:
        check("seed columns finite " + r["method_id"] + " " + r["seed"],
              all(math.isfinite(float(r[k])) and 0.0 <= float(r[k]) <= 1.0 for k in METRICS)
              and int(r["evaluation_rows"]) == 2067)

    # Recompute every trainable per-seed metric directly from raw predictions.
    e1 = pd.read_csv(PAPER / "E1/results/test_metrics_per_seed.csv")
    e1_expected = {r["method_id"] + ":" + str(int(r["seed"])): r for r in pers if r["method_id"].startswith("e1_")}
    for _, sr in e1.iterrows():
        mid = "e1_deberta_v3_large" if sr["model"] == "deberta_v3_large" else "e1_roberta_large"
        seed = int(sr["seed"])
        key = mid + ":" + str(seed)
        row = e1_expected[key]
        pred_path = PAPER / "E1/results/test_predictions" / "{}__seed-{}.csv".format(sr["model"], seed)
        pp = pd.read_csv(pred_path)
        assert len(pp) == 2067
        got = metric(pp["label"].to_numpy(), pp["pred"].to_numpy(), pp["prob_fake"].to_numpy())
        for m in METRICS:
            check("E1 raw recompute " + key + " " + m, close(got[m], sr[m]) and close(got[m], row[m]), (got[m], sr[m], row[m]))
        check("E1 prediction hash " + key, sha256(pred_path) == row["prediction_sha256"] == sr["test_predictions_sha256"])
        check("E1 source hash " + key, sha256(PAPER / "E1/results/test_metrics_per_seed.csv") == row["source_file_sha256"])
    e1main = pd.read_csv(PAPER / "E1/results/E1_main_table.csv")
    for mid, name in [("e1_deberta_v3_large", "DeBERTa-v3-large"), ("e1_roberta_large", "RoBERTa-large")]:
        s = next(x for x in summ if x["summary_id"] == mid)
        b = e1main[e1main.method == name].iloc[0]
        for m in METRICS:
            check("E1 main-table mean " + mid + " " + m, close(s[m + "_mean"], b[m + "_mean"]))
            check("E1 main-table std " + mid + " " + m, close(s[m + "_sample_std"], b[m + "_std"]))

    e4 = pd.read_csv(PAPER / "E4/results/E4_per_seed.csv")
    e4_meta = {"M4|3t": ("e4_m4_3t", "e4_m4_3t"), "M4|2t+writes": ("e4_m4_2t_writes", "e4_m4_2t_writes")}
    for group, (mid, runslug) in e4_meta.items():
        for seed in range(5):
            row = next(r for r in pers if r["method_id"] == mid and int(r["seed"]) == seed)
            src = e4[(e4.group == group) & (e4.seed == seed)].iloc[0]
            npz = np.load(PAPER / "E4/runs/prod" / runslug / "seed_{}".format(seed) / "test_predictions.npz")
            y = npz["label"]
            pred = npz["prob"].argmax(axis=1)
            prob = npz["prob"][:, 1]
            got = metric(y, pred, prob)
            for m in METRICS:
                check("E4 raw recompute " + mid + " " + str(seed) + " " + m,
                      close(got[m], src[m]) and close(got[m], row[m]), (got[m], src[m], row[m]))
            check("E4 prediction hash " + mid + " " + str(seed),
                  sha256(archived_path(row["prediction_file"])) == row["prediction_sha256"])
    for mid, group in [("e4_m4_3t", "M4|3t"), ("e4_m4_2t_writes", "M4|2t+writes")]:
        s = next(x for x in summ if x["summary_id"] == mid)
        b = pd.read_csv(PAPER / "E4/results/E4_main_table.csv")
        b = b[b.group == group].iloc[0]
        for m in METRICS:
            check("E4 main-table mean " + mid + " " + m, close(s[m + "_mean"], b[m + "_mean"]))
            check("E4 main-table std " + mid + " " + m, close(s[m + "_sample_std"], b[m + "_sd"]))

    t21 = json.loads((REPO / "Full Experiments/results/t21_main_table.json").read_text(encoding="utf-8"))
    proj = REPO / "Full Experiments/server_archive/trustreview/proj"
    for g in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
        mid = "ref_full_" + g.lower()
        s = next(x for x in summ if x["summary_id"] == mid)
        for r in t21["per_run"][g]:
            seed = int(r["seed"])
            row = next(x for x in pers if x["method_id"] == mid and int(x["seed"]) == seed)
            npz = np.load(proj / r["dir"] / "test_predictions.npz")
            y = npz["label"]
            got = metric(y, npz["prob"].argmax(axis=1), npz["prob"][:, 1])
            for m in METRICS:
                check("full ref raw recompute " + g + " " + str(seed) + " " + m, close(got[m], row[m]))
                if not close(s[m + "_mean"], t21["summary"][g]["argmax_" + ("acc" if m == "accuracy" else m)]["mean"]):
                    raise AssertionError("t21 mean mismatch")
        check("t21 source hash " + g, sha256(REPO / "Full Experiments/results/t21_main_table.json") == next(x for x in pers if x["method_id"] == mid)["source_file_sha256"])

    # M0|3t and its standalone comparison is based on E4's audited reuse.
    audit = json.loads((PAPER / "E4/results/E4_reuse_audit.json").read_text(encoding="utf-8"))
    for seed in range(5):
        row = next(x for x in pers if x["method_id"] == "ref_m0_3t" and int(x["seed"]) == seed)
        for m in METRICS:
            check("M0|3t audit value " + str(seed) + " " + m, close(row[m], audit["metrics"]["M0_3t"][str(seed)][m]))
        npz = np.load(archived_path(row["prediction_file"]))
        got = metric(npz["label"], npz["prob"].argmax(axis=1), npz["prob"][:, 1])
        for m in METRICS:
            check("M0|3t raw recompute " + str(seed) + " " + m, close(got[m], row[m]))

    # Summary means and sample standard deviations must be recomputable.
    for s in summ:
        if s["summary_view"] == "full_reported_seed_set":
            sub = [r for r in pers if r["method_id"] == s["method_id"]]
        else:
            sub = [r for r in pers if r["method_id"] == s["method_id"] and int(r["seed"]) in range(5)]
        check("summary covers all rows " + s["summary_id"], s["seed_list"] == ",".join(str(int(r["seed"])) for r in sub) and int(s["n_seeds"]) == len(sub))
        for m in METRICS:
            a = np.asarray([float(r[m]) for r in sub], dtype=np.float64)
            check("summary mean recompute " + s["summary_id"] + " " + m, close(float(a.mean()), s[m + "_mean"], 1e-14))
            check("summary std recompute " + s["summary_id"] + " " + m, close(float(a.std(ddof=1)), s[m + "_sample_std"], 1e-14))
    base = [s for s in summ if s["summary_view"] == "full_reported_seed_set"]
    paired = [s for s in summ if s["summary_view"] == "paired_reference_subset"]
    check("one primary summary per trainable method", len(base) == 13 and len(paired) == 1)
    check("paired subset is M4 seeds 0-4 only",
          paired[0]["method_id"] == "ref_full_m4" and paired[0]["seed_list"] == "0,1,2,3,4" and paired[0]["n_seeds"] == "5")
    new_eligible = [s for s in summ if s["new_method_completion_eligible"] == "true"]
    check("four and only four new methods count toward completion", {s["method_id"] for s in new_eligible} == expected_new and len(new_eligible) == 4)
    # Compare reference means/SD against source summaries.
    for g in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
        s = next(x for x in summ if x["summary_id"] == "ref_full_" + g.lower())
        for m in METRICS:
            src = t21["summary"][g]["argmax_" + ("acc" if m == "accuracy" else m)]
            check("t21 summary equality " + g + " " + m, close(s[m + "_mean"], src["mean"]) and close(s[m + "_sample_std"], src["sd"]))
    e4main = pd.read_csv(PAPER / "E4/results/E4_main_table.csv")
    for mid, grp in [("ref_m0_3t", "M0|3t")]:
        s = next(x for x in summ if x["summary_id"] == mid)
        b = e4main[(e4main.group == grp) & (e4main.n == 5)].iloc[0]
        for m in METRICS:
            check("E4 reference mean " + mid + " " + m, close(s[m + "_mean"], b[m + "_mean"]))
            check("E4 reference std " + mid + " " + m, close(s[m + "_sample_std"], b[m + "_sd"]))
    m4main = e4main[(e4main.group == "M4|2t") & (e4main.n == 5)].iloc[0]
    for m in METRICS:
        check("M4 paired summary equals E4 paired row " + m, close(paired[0][m + "_mean"], m4main[m + "_mean"]) and close(paired[0][m + "_sample_std"], m4main[m + "_sd"]))
    check("crosswalk explains alias and paired view", len(cross) == 4 and all(float(r["max_abs_metric_difference"]) <= 1e-12 for r in cross))
    check("no E4 reference duplicate registered", "e4_m4_2t" not in counts and "e4_m0_2t" not in counts and "e4_m0_3t" not in counts)

    # Threshold metadata and timing provenance for per-seed rows.
    for r in pers:
        check("trainable id fields " + r["method_id"] + " " + r["seed"],
              r["is_trainable"] == "true" and r["has_training_randomness"] == "true"
              and r["decision_rule"] == "argmax" and close(r["threshold"], 0.5)
              and r["threshold_type"] == "argmax_equivalent_probability_boundary"
              and r["threshold_source"] == "model_output_argmax_no_tuning")
        if r["method_id"].startswith("e1_"):
            log = PAPER / "E1/logs" / "test_{}_seed{}.log".format(r["method_id"].replace("e1_deberta_v3_large", "deberta_v3_large").replace("e1_roberta_large", "roberta_large"), r["seed"])
            check("E1 generated at from log mtime " + r["method_id"] + r["seed"], r["generated_at"] == datetime.fromtimestamp(log.stat().st_mtime, TZ).isoformat(timespec="seconds"))
            check("E1 run start not recorded " + r["method_id"] + r["seed"], r["run_started_at"] == "" and r["run_started_at_source"] == "not_recorded_in_archive")
        elif r["method_id"].startswith("e4_"):
            slug = "m4_3t" if r["method_id"] == "e4_m4_3t" else "m4_2t_writes"
            log = PAPER / "E4/logs/train" / "{}_s{}.log".format(slug, r["seed"])
            check("E4 generated at from log mtime " + r["method_id"] + r["seed"], r["generated_at"] == datetime.fromtimestamp(log.stat().st_mtime, TZ).isoformat(timespec="seconds"))
            prov = NEXT_E4_PROV[(r["method_id"], int(r["seed"]))]
            check("E4 run start from provenance " + r["method_id"] + r["seed"], r["run_started_at"] == prov)
        else:
            check("reference generated_at not recorded " + r["method_id"] + r["seed"],
                  r["generated_at"] == "" and r["generated_at_source"] == "not_recorded_in_archive"
                  and r["generated_at_type"] == "not_recorded_in_archive" and r["run_started_at"] != "")
        if r["source_file_sha256"] != sha256(archived_path(r["source_file"])):
            errors.append({"check": "source_file sha at row", "detail": r["method_id"] + " " + r["seed"]})
        check("source hash row " + r["method_id"] + r["seed"], r["source_file_sha256"] == sha256(archived_path(r["source_file"])))
        check("prediction sha row " + r["method_id"] + r["seed"], r["prediction_sha256"] == sha256(archived_path(r["prediction_file"])))

    # Register structural checks.
    check("register has 19 method rows", len(reg) == 19 and len({r["method_id"] for r in reg}) == 19)
    tr = [r for r in reg if r["is_trainable"] == "true"]
    fr = [r for r in reg if r["is_trainable"] == "false"]
    check("register trainable 13 and frozen 6", len(tr) == 13 and len(fr) == 6)
    check("register trainable ids match summaries", {r["method_id"] for r in tr} == {s["method_id"] for s in base})
    for r in tr:
        s = next(x for x in base if x["method_id"] == r["method_id"])
        check("trainable register metadata " + r["method_id"],
              r["seed_variance_applicable"] == "true" and r["n_training_seeds"] == s["n_seeds"]
              and r["n_eval_repeats"] == "" and r["threshold_type"] == "argmax_equivalent_probability_boundary")
    check("only frozen rows n_eval_repeats=2", all(r["n_eval_repeats"] == "2" for r in fr))
    check("frozen has zero training seeds", all(r["n_training_seeds"] == "0" for r in fr))

    # Recompute every frozen score metric from score files, and compare detail rows.
    sys.path.insert(0, str(PAPER))
    import baseline_common as bc
    inputs = {split: bc.load_inputs(split) for split in ("validation", "test")}
    labels = {split: [x["label"] for x in inputs[split]] for split in inputs}
    rowids = {split: [x["row_id"] for x in inputs[split]] for split in inputs}
    e3_repro = json.loads((PAPER / "E3/results/E3_reproducibility_summary.json").read_text(encoding="utf-8"))
    e3_lock = json.loads((PAPER / "E3/results/thresholds_lock.json").read_text(encoding="utf-8"))
    e2_repro = json.loads((PAPER / "E2/results/reproducibility_alignscore.json").read_text(encoding="utf-8"))
    e2_lock = json.loads((PAPER / "E2/results/thresholds_lock.json").read_text(encoding="utf-8"))
    dove_repro = json.loads((PAPER / "E2/results/dovescore_reproducibility.json").read_text(encoding="utf-8"))
    dove_lock = json.loads((PAPER / "E2/results/dovescore_thresholds_lock.json").read_text(encoding="utf-8"))
    dove_prov = json.loads((PAPER / "E2/results/dovescore_provenance.json").read_text(encoding="utf-8"))
    expected_threshold = {"frozen_alignscore_large": e2_lock["threshold"], "frozen_dovescore_deepseek": dove_lock["threshold"],
                          **{next(k for k, v in {"frozen_cosine_full": "Cosine-full", "frozen_cosine_single_window": "Cosine-single-window",
                                                   "frozen_nli_sentence_mean": "NLI-sentence-mean", "frozen_nli_single_window": "NLI-single-window"}.items() if v == name): e3_lock["methods"][name]["threshold"] for name in ["Cosine-full", "Cosine-single-window", "NLI-sentence-mean", "NLI-single-window"]}}
    prefix = {"frozen_cosine_full": "cosine_full", "frozen_cosine_single_window": "cosine_single",
              "frozen_nli_sentence_mean": "nli_sentence", "frozen_nli_single_window": "nli_single"}
    for r in fr:
        mid = r["method_id"]
        check("frozen threshold " + mid, close(r["threshold"], expected_threshold[mid], 1e-15))
        if mid == "frozen_dovescore_deepseek":
            check("Dove type and stability", r["method_type"] == "frozen_api_scorer" and r["stability_check"] == dove_repro["stability_check"] == "differences_observed_report_and_investigate")
            for split in ("validation", "test"):
                check("Dove max abs diff " + split, close(r["max_abs_score_diff_" + split], dove_repro["splits"][split]["max_abs_diff"]["total_score"], 0.0))
                check("Dove flips " + split, int(float(r["prediction_flips_" + split])) == dove_repro["splits"][split]["prediction_flips_at_locked_threshold"])
            for split in ("validation", "test"):
                p = dove_prov["passes"]["{}_primary".format(split)]
                # verify raw score values and generated times from exact per-row JSONL
                vals = {}
                with open(PAPER / "E2" / p["path"], "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rec = json.loads(line)
                            vals[rec["row_id"]] = 1.0 - float(rec["result"]["total_score"])
                scores = [vals[i] for i in rowids[split]]
                mm = bc.metrics_at_threshold(labels[split], scores, float(r["threshold"]))
                for m in METRICS:
                    check("Dove raw primary recompute " + split + " " + m, close(mm[m], r["primary_{}_macro_f1".format(split)] if m == "macro_f1" else r["primary_{}_{}".format(split, m)]))
                # detailed times mirror provenance pass end
                dd = next(x for x in det if x["method_id"] == mid and x["split"] == split and x["run"] == "primary")
                check("Dove primary time " + split, dd["generated_at_start"] == p["first_generated_at"] and dd["generated_at_end"] == p["last_generated_at"] and dd["score_file_sha256"] == p["sha256"])
                p2 = dove_prov["passes"]["{}_repeat2".format(split)]
                vals2 = {}
                with open(PAPER / "E2" / p2["path"], "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rec = json.loads(line)
                            vals2[rec["row_id"]] = 1.0 - float(rec["result"]["total_score"])
                scores2 = [vals2[i] for i in rowids[split]]
                mm2 = bc.metrics_at_threshold(labels[split], scores2, float(r["threshold"]))
                for m in METRICS:
                    check("Dove raw repeat2 recompute " + split + " " + m, close(mm2[m], float(r["repeat2_{}_{}".format(split, m)])))
        else:
            check("local frozen type and exact stability " + mid, r["method_type"] == "deterministic_frozen" and r["stability_check"] == "exact_match")
            check("local frozen zero stability fields " + mid,
                  float(r["max_abs_score_diff_validation"]) == 0.0 and float(r["max_abs_score_diff_test"]) == 0.0
                  and int(float(r["prediction_flips_validation"])) == 0 and int(float(r["prediction_flips_test"])) == 0)
            for split in ("validation", "test"):
                for run in ("primary", "repeat2"):
                    if mid == "frozen_alignscore_large":
                        fname = "alignscore_{}{}.csv".format(split, "" if run == "primary" else "_repeat2")
                        path = PAPER / "E2/scores" / fname
                    else:
                        fname = "{}_{}{}.csv".format(prefix[mid], split, "" if run == "primary" else "_repeat2")
                        path = PAPER / "E3/scores" / fname
                    df = pd.read_csv(path).set_index("row_id").loc[rowids[split]]
                    mm = bc.metrics_at_threshold(labels[split], df["fake_score"].astype(float).tolist(), float(r["threshold"]))
                    for m in METRICS:
                        col = "{}_{}_{}".format(run, split, m)
                        check("frozen raw recompute " + mid + " " + split + " " + run + " " + m, close(mm[m], float(r[col])))
                    dd = next(x for x in det if x["method_id"] == mid and x["split"] == split and x["run"] == run)
                    check("local frozen detail matches register " + mid + split + run, all(close(dd[m], mm[m]) for m in METRICS))
                    check("local frozen time is file mtime " + mid + split + run, dd["generated_at_start"] == datetime.fromtimestamp(path.stat().st_mtime, TZ).isoformat(timespec="seconds") and dd["generated_at_end"] == dd["generated_at_start"])
                    check("local frozen score hash " + mid + split + run, dd["score_file_sha256"] == sha256(path))
    # Verified registration counts for frozen view.
    check("frozen detail has 24 rows", len(det) == 24 and len({(d["method_id"], d["split"], d["run"]) for d in det}) == 24)
    for r in fr:
        check("frozen generated-time fields present " + r["method_id"], all(r[k] for k in ["primary_validation_generated_at", "primary_test_generated_at", "repeat2_validation_generated_at", "repeat2_test_generated_at"]))

    out = {"passed": len(errors) == 0, "n_checks": len(checks), "checks": checks, "errors": errors,
           "summary_counts": {"per_seed_rows": len(pers), "trainable_methods": len(base), "summary_rows": len(summ), "register_rows": len(reg), "frozen_detail_rows": len(det)},
           "counts": {"new_trainable_rows": sum(r["evidence_role"] == "new_trainable" for r in pers), "existing_reference_rows": sum(r["evidence_role"] == "existing_multiseed_reference" for r in pers), "deterministic_frozen": sum(r["method_type"] == "deterministic_frozen" for r in fr), "frozen_api_scorer": sum(r["method_type"] == "frozen_api_scorer" for r in fr)}}
    (RESULTS / "E5_final_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not errors:
        write_provenance(pers, det)
    print("E5_FINAL_AUDIT", "PASSED" if not errors else "FAILED", "checks", len(checks), "errors", len(errors))
    if errors:
        print(json.dumps(errors[:20], ensure_ascii=False))
        raise SystemExit(1)


def e4_provenance_starts():
    out = {}
    for mid, slug in [("e4_m4_3t", "e4_m4_3t"), ("e4_m4_2t_writes", "e4_m4_2t_writes")]:
        for s in range(5):
            p = PAPER / "E4/runs/prod" / slug / "seed_{}".format(s) / "provenance.json"
            dt = datetime.fromisoformat(json.loads(p.read_text(encoding="utf-8"))["created_at"]).replace(tzinfo=TZ)
            out[(mid, s)] = dt.isoformat(timespec="seconds")
    return out


NEXT_E4_PROV = e4_provenance_starts()


if __name__ == "__main__":
    main()
