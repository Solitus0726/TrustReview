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

E6 = Path(__file__).resolve().parents[1]
PAPER = E6.parent
REPO = PAPER.parents[1]
RESULTS = E6 / "results"
TZ = timezone(timedelta(hours=8))
sys.path.insert(0, str(PAPER))
import baseline_common as bc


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


TYPE_ORDER = ["Human-real", "LLM-real", "LLM-fake", "Spliced"]
FAKE_TYPES = ["LLM-fake", "Spliced"]
NEG_DEFS = ["all_label0", "human_real_only"]
METRICS = ["macro_f1", "accuracy", "auroc", "precision", "recall", "fpr", "balanced_accuracy"]
TESTS = []
ERRORS = []


def check(name, cond, detail=None):
    TESTS.append(name)
    if not cond:
        ERRORS.append({"check": name, "detail": str(detail)[:600]})


def close(a, b, tol=1e-12):
    return abs(float(a) - float(b)) <= tol


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def obs(y, pred, score):
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    tnr = tn / (tn + fp) if tn + fp else float("nan")
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")), "auroc": float(roc_auc_score(y, score)),
            "precision": precision, "recall": recall, "fpr": fpr, "balanced_accuracy": 0.5 * (recall + tnr)}


def boot_extra(y, pred, score, W):
    b = bc.bootstrap_single(y.tolist(), score.tolist(), 0.5, W)
    out = {k: np.asarray(v, dtype=np.float64) for k, v in b.items()}
    yb = y.astype(bool)
    pb = pred.astype(bool)
    Wf = W.astype(np.float64)
    tp = Wf[:, yb & pb].sum(axis=1)
    fn = Wf[:, yb & ~pb].sum(axis=1)
    fp = Wf[:, ~yb & pb].sum(axis=1)
    tn = Wf[:, ~yb & ~pb].sum(axis=1)

    def ratio(a, b):
        o = np.full(a.shape, np.nan, dtype=np.float64)
        np.divide(a, b, out=o, where=b != 0)
        return o

    out["precision"] = ratio(tp, tp + fp)
    out["recall"] = ratio(tp, tp + fn)
    out["fpr"] = ratio(fp, fp + tn)
    out["balanced_accuracy"] = 0.5 * (out["recall"] + ratio(tn, tn + fp))
    return out


def write_provenance(meta, manifest):
    inputs = {}
    for relpath in [
        'paper_revision/E6experiment_plan.md', 'Paper revision/E1/results/test_metrics_per_seed.csv',
        'Paper revision/E1/results/test_predictions/deberta_v3_large__seed-0.csv',
        'Paper revision/E1/results/test_predictions/deberta_v3_large__seed-1.csv',
        'Paper revision/E1/results/test_predictions/deberta_v3_large__seed-2.csv',
        'paper_revision/E1/results/test_predictions/deberta_v3_large__seed-3.csv',
        'paper_revision/E1/results/test_predictions/deberta_v3_large__seed-4.csv',
        'paper_revision/E1/results/test_predictions/roberta_large__seed-0.csv',
        'paper_revision/E1/results/test_predictions/roberta_large__seed-1.csv',
        'paper_revision/E1/results/test_predictions/roberta_large__seed-2.csv',
        'paper_revision/E1/results/test_predictions/roberta_large__seed-3.csv',
        'paper_revision/E1/results/test_predictions/roberta_large__seed-4.csv',
        'paper_revision/E2/results/bootstrap_test_weights.npz', 'paper_revision/E4/results/E4_reuse_audit.json',
        'paper_revision/E4/results/E4_per_seed.csv', 'paper_revision/E6/results/E6_type_manifest.csv',
        'paper_revision/E6/results/E6_type_scope_audit.json', 'paper_revision/E6/results/E6_evaluation_metadata.json',
        "Full Experiments/code/data/rebu_reviews/dataset0416_rebuttal.csv", 'Paper revision/E1/data/e1_split.csv',
    ]:
        inputs[relpath] = sha256(archived_path(relpath))
    audit = json.loads((PAPER / "E4/results/E4_reuse_audit.json").read_text(encoding="utf-8"))
    for seed in range(10):
        p = Path(audit["assets"]["M4_2t"][str(seed)]["test_predictions"])
        inputs[p.resolve().relative_to(REPO.resolve()).as_posix()] = sha256(p)
    outputs = {}
    for p in sorted(RESULTS.glob("*")):
        if p.is_file() and p.name != "E6_provenance.json":
            outputs[str(p.relative_to(REPO)).replace("\\", "/")] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    readme = E6 / "README.md"
    if readme.exists():
        outputs[str(readme.relative_to(REPO)).replace("\\", "/")] = {"sha256": sha256(readme), "bytes": readme.stat().st_size}
    import sklearn
    prov = {
        "status": "complete",
        "ledger_generated_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "scope": {"primary_model": "M4 (seed 0-9, 10 seeds)", "secondary_descriptive_models": ["DeBERTa-v3-large", "RoBERTa-large"],
                  "secondary_m4_subset": "seed 0-4", "secondary_text_seed_sets": "0-4 each",
                  "n_type_per_seed_rows": 80, "n_type_summary_rows": 16, "n_subtype_per_seed_rows": 80,
                  "n_subtype_summary_rows": 16, "n_bootstrap_arrays": 144, "bootstrap_reps": 1000,
                  "bootstrap_seed": 20261216},
        "inputs_sha256": inputs,
        "outputs_sha256": outputs,
        "code_sha256": {x: sha256(E6 / "code" / x) for x in ["build_e6_manifest.py", "evaluate_e6_breakdown.py", "verify_e6.py"]},
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "final_audit": {"path": 'paper_revision/E6/results/E6_final_audit.json', "passed": True, "n_checks": len(TESTS), "errors": len(ERRORS)},
        "notes": ["CPU-only local analysis. No model training, no new inference, no threshold tuning by type.",
                  "Primary model is M4 with seeds 0-9. E1 DeBERTa-v3-large and RoBERTa-large are predeclared secondary descriptive baselines with seeds 0-4; the secondary M4 scope is its own seed 0-4 subset.",
                  "Secondary text comparisons are descriptive only. No model superiority or equivalence tests were run.",
                  "Injected is absent from CSV and XLSX and was not constructed. E6 current-data breakdown is not an E7 external human-labelled evaluation."],
        "commands": ['D:\\Python\\python.exe paper_revision\\E6\\code\\build_e6_manifest.py',
                     'D:\\Python\\python.exe paper_revision\\E6\\code\\evaluate_e6_breakdown.py',
                     'D:\\Python\\python.exe paper_revision\\E6\\code\\verify_e6.py'],
    }
    (RESULTS / "E6_provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_raw_records(manifest, W):
    rowids = manifest["row_id"].to_numpy(np.int64)
    y = manifest["label"].to_numpy(np.int64)
    audit = json.loads((PAPER / "E4/results/E4_reuse_audit.json").read_text(encoding="utf-8"))
    recs = {}
    for seed in range(10):
        a = audit["assets"]["M4_2t"][str(seed)]
        z = np.load(a["test_predictions"])
        t = tuple(z["node_id"].astype(np.int64))
        check("M4 node ids " + str(seed), np.array_equal(z["node_id"].astype(np.int64), rowids))
        check("M4 labels " + str(seed), np.array_equal(z["label"].astype(np.int64), y))
        score = z["prob"][:, 1].astype(np.float64)
        pred = z["prob"].argmax(axis=1).astype(np.int64)
        check("M4 argmax threshold " + str(seed), np.array_equal(pred, (score >= 0.5).astype(np.int64)))
        recs[("m4_2t", seed)] = (y.copy(), pred, score)
    e1 = pd.read_csv(PAPER / "E1/results/test_metrics_per_seed.csv")
    for model in ["deberta_v3_large", "roberta_large"]:
        for seed in range(5):
            p = pd.read_csv(PAPER / "E1/results/test_predictions" / "{}__seed-{}.csv".format(model, seed))
            p = p.set_index("row_id").loc[rowids].reset_index()
            score = p["prob_fake"].to_numpy(np.float64)
            pred = p["pred"].to_numpy(np.int64)
            check("E1 labels " + model + str(seed), np.array_equal(p["label"].astype(np.int64).to_numpy(), y))
            check("E1 pred == prob>=.5 " + model + str(seed), np.array_equal(pred, (score >= 0.5).astype(np.int64)))
            recs[(model, seed)] = (y.copy(), pred, score)
    return recs


def main():
    manifest = pd.read_csv(RESULTS / "E6_type_manifest.csv")
    audit = json.loads((RESULTS / "E6_type_scope_audit.json").read_text(encoding="utf-8"))
    meta = json.loads((RESULTS / "E6_evaluation_metadata.json").read_text(encoding="utf-8"))
    l1 = read_csv(RESULTS / "E6_type_breakdown_per_seed.csv")
    l2 = read_csv(RESULTS / "E6_subtype_vs_real_per_seed.csv")
    s1 = read_csv(RESULTS / "E6_type_breakdown_summary.csv")
    s2 = read_csv(RESULTS / "E6_subtype_vs_real_summary.csv")
    checks0 = len(TESTS)

    check("manifest row count", len(manifest) == 2067 and manifest.row_id.is_unique)
    cnt = manifest.type_name.value_counts().to_dict()
    check("manifest type counts", cnt == {"Human-real": 964, "LLM-real": 111, "LLM-fake": 441, "Spliced": 551}, cnt)
    ptype = manifest.groupby("type_name").Paper_id.nunique().to_dict()
    check("manifest type paper counts", ptype == {"Human-real": 435, "LLM-real": 111, "LLM-fake": 435, "Spliced": 429}, ptype)
    check("scope audit count coincides", audit["counts"]["test_type"] == cnt and audit["counts"]["test_type_papers"] == ptype)
    check("scope audit source hash", audit["raw_csv"]["sha256"] == sha256(archived_path(audit["raw_csv"]["path"])))
    check("scope audit split hash", audit["split"]["sha256"] == sha256(archived_path(audit["split"]["path"])))
    check("scope audit weight hash", audit["bootstrap_weights"]["sha256"] == sha256(archived_path(audit["bootstrap_weights"]["path"])))
    check("pre_label all null", audit["xlsx"]["pre_label_nonempty"] == 0)
    check("no injected/human_fake column", audit["xlsx"]["injected_or_human_fake_columns"] == [])
    check("concat file source shape", audit["file_source"]["all_two_json_names_joined_by_plus"] and audit["file_source"]["concatenate_rows"] == 3650)
    wnpz = np.load(PAPER / "E2/results/bootstrap_test_weights.npz", allow_pickle=False)
    W = wnpz["weights"].astype(np.float64)
    check("weights row ids equal manifest", np.array_equal(wnpz["row_ids"].astype(np.int64), manifest.row_id.to_numpy(np.int64)))
    check("weights shape and seed", W.shape == (1000, 2067) and int(wnpz["seed"]) == 20261216 and int(wnpz["reps"]) == 1000)

    recs = build_raw_records(manifest, W)
    y = manifest["label"].to_numpy(np.int64)
    tmask = {t: (manifest["type_name"].to_numpy() == t) for t in TYPE_ORDER}
    scopes = {
        "primary_m4_10seed": ("m4_2t", list(range(10)), "primary_main", "0-9"),
        "secondary_m4_seed0_4": ("m4_2t", list(range(5)), "secondary_descriptive", "0-4"),
        "secondary_deberta_v3_large_seed0_4": ("deberta_v3_large", list(range(5)), "secondary_descriptive", "0-4"),
        "secondary_roberta_large_seed0_4": ("roberta_large", list(range(5)), "secondary_descriptive", "0-4"),
    }
    check("all expected model/seed predictions present", set(recs) == set([("m4_2t", i) for i in range(10)] + [("deberta_v3_large", i) for i in range(5)] + [("roberta_large", i) for i in range(5)]))
    # Validate all full-test metrics against archived per-seed main results.
    e4p = pd.read_csv(PAPER / "E4/results/E4_per_seed.csv")
    for seed in range(10):
        yy, pred, score = recs[("m4_2t", seed)]
        got = obs(yy, pred, score)
        ref = e4p[(e4p.group == "M4|2t") & (e4p.seed == seed)].iloc[0]
        check("M4 full test metric matches E4 seed %d" % seed,
              all(close(got[m], ref[m]) for m in ("macro_f1", "accuracy", "auroc")), (got, ref.to_dict()))
    e1p = pd.read_csv(PAPER / "E1/results/test_metrics_per_seed.csv")
    for model in ["deberta_v3_large", "roberta_large"]:
        for seed in range(5):
            yy, pred, score = recs[(model, seed)]
            got = obs(yy, pred, score)
            ref = e1p[(e1p.model == model) & (e1p.seed == seed)].iloc[0]
            check("E1 full test metric matches E1 " + model + " " + str(seed),
                  all(close(got[m], ref[m]) for m in ("macro_f1", "accuracy", "auroc")))
    # Per-seed type table and stored bootstrap arrays.
    check("l1 per seed has 80 rows", len(l1) == 80 and len({(r["model_id"], r["seed"], r["type_name"]) for r in l1}) == 80)
    check("l2 per seed has 80 rows", len(l2) == 80 and len({(r["model_id"], r["seed"], r["subtype"], r["negative_definition"]) for r in l2}) == 80)
    boot = np.load(RESULTS / "E6_bootstrap_values.npz", allow_pickle=False)
    expected_keys = set()
    # Independently recompute all per-seed and bootstrap values.
    for r in l1:
        mid = r["model_id"]; seed = int(r["seed"]); t = r["type_name"]
        yy, pred, score = recs[(mid, seed)]
        mask = tmask[t]
        y_t = yy[mask]; p_t = pred[mask]; s_t = score[mask]
        n = int(mask.sum())
        check("l1 n " + mid + str(seed) + t, int(r["n_reviews"]) == n)
        pf = int(p_t.sum())
        check("l1 predicted count " + mid + str(seed) + t, int(r["pred_fake_count"]) == pf and int(r["pred_true_count"]) == n - pf)
        check("l1 rate " + mid + str(seed) + t, close(r["pred_fake_rate"], pf / n))
        check("l1 accuracy " + mid + str(seed) + t, close(r["type_accuracy"], np.mean(p_t == y_t)))
        q = np.quantile(s_t, [0.10, 0.25, 0.50, 0.75, 0.90])
        check("l1 quantiles " + mid + str(seed) + t,
              all(close(r[k], v) for k, v in zip(["fake_score_q10", "fake_score_q25", "fake_score_median", "fake_score_q75", "fake_score_q90"], q)))
        # Bootstrap arrays
        Ws = W[:, mask]
        br = Ws[:, p_t.astype(bool)].sum(axis=1) / Ws.sum(axis=1)
        ba = Ws[:, (p_t == y_t)].sum(axis=1) / Ws.sum(axis=1)
        # Save by lookup later
        if not hasattr(main, "_l1boot"):
            main._l1boot = {}
        main._l1boot[(mid, seed, t)] = (br, ba)
    for r in l2:
        mid = r["model_id"]; seed = int(r["seed"]); subtype = r["subtype"]; nd = r["negative_definition"]
        yy, pred, score = recs[(mid, seed)]
        pos = tmask[subtype]
        neg = (yy == 0) if nd == "all_label0" else tmask["Human-real"]
        mask = pos | neg
        yb = pos[mask].astype(np.int64); pb = pred[mask]; sb = score[mask]
        got = obs(yb, pb, sb)
        for m in ("tp", "fn", "fp", "tn", "macro_f1", "accuracy", "auroc", "precision", "recall", "fpr", "balanced_accuracy"):
            check("l2 " + m + " " + mid + str(seed) + subtype + nd, close(r[m], got[m]))
        check("l2 n " + mid + str(seed) + subtype + nd, int(r["n_pos"]) == int(pos.sum()) and int(r["n_neg"]) == int(neg.sum()))
        # bootstrap arrays
        if not hasattr(main, "_l2boot"):
            main._l2boot = {}
        main._l2boot[(mid, seed, subtype, nd)] = boot_extra(yb, pb, sb, W[:, mask])
        for m in METRICS:
            expected_keys.add("l2__{}__{}__{}__{}".format(next(k for k, v in scopes.items() if v[0] == mid and seed in v[1]), subtype.replace("-", "_"), nd, m))

    # Summary table means/sd and bootstrap CI independent checks.
    check("type summary 16 rows", len(s1) == 16 and len({(r["scope_id"], r["type_name"]) for r in s1}) == 16)
    check("subtype summary 16 rows", len(s2) == 16 and len({(r["scope_id"], r["subtype"], r["negative_definition"]) for r in s2}) == 16)
    for r in s1:
        sid = r["scope_id"]; mid, seeds, role, seed_set = scopes[sid]; t = r["type_name"]
        raw = [x for x in l1 if x["model_id"] == mid and int(x["seed"]) in seeds and x["type_name"] == t]
        check("s1 row count " + sid + t, len(raw) == len(seeds))
        for metric in ("pred_fake_rate", "type_accuracy"):
            vals = [float(x[metric]) for x in raw]
            check("s1 mean " + sid + t + metric, close(r[metric + "_mean"], np.mean(vals)))
            check("s1 std " + sid + t + metric, close(r[metric + "_sample_std"], np.std(vals, ddof=1)))
            if metric == "pred_fake_rate":
                ba = np.mean([main._l1boot[(mid, s, t)][0] for s in seeds], axis=0)
            else:
                ba = np.mean([main._l1boot[(mid, s, t)][1] for s in seeds], axis=0)
            q = np.quantile(ba, [0.025, 0.975])
            check("s1 ci " + sid + t + metric, close(r[metric + "_ci_low"], q[0]) and close(r[metric + "_ci_high"], q[1]))
            check("s1 valid " + sid + t + metric, int(r[metric + "_valid_replicates"]) == 1000)
            if metric == "pred_fake_rate":
                key = "l1__{}__{}__pred_fake_rate".format(sid, t.replace("-", "_"))
                check("stored bootstrap " + key, key in boot.files and np.allclose(boot[key], ba, atol=1e-12, rtol=0))
    for r in s2:
        sid = r["scope_id"]; mid, seeds, role, seed_set = scopes[sid]; subtype = r["subtype"]; nd = r["negative_definition"]
        raw = [x for x in l2 if x["model_id"] == mid and int(x["seed"]) in seeds and x["subtype"] == subtype and x["negative_definition"] == nd]
        check("s2 count " + sid + subtype + nd, len(raw) == len(seeds))
        for metric in METRICS:
            vals = [float(x[metric]) for x in raw]
            check("s2 mean " + sid + subtype + nd + metric, close(r[metric + "_mean"], np.mean(vals)))
            check("s2 std " + sid + subtype + nd + metric, close(r[metric + "_sample_std"], np.std(vals, ddof=1)))
            ba = np.mean([main._l2boot[(mid, s, subtype, nd)][metric] for s in seeds], axis=0)
            q = np.quantile(ba, [0.025, 0.975])
            check("s2 ci " + sid + subtype + nd + metric, close(r[metric + "_ci_low"], q[0]) and close(r[metric + "_ci_high"], q[1]))
            key = "l2__{}__{}__{}__{}".format(sid, subtype.replace("-", "_"), nd, metric)
            check("stored bootstrap " + key, key in boot.files and np.allclose(boot[key], ba, atol=1e-12, rtol=0))
            check("s2 valid " + key, int(r[metric + "_valid_replicates"]) == 1000)

    # No extra models or scopes, all raw values finite, no missing cells in used fields.
    expected_models = {"m4_2t", "deberta_v3_large", "roberta_large"}
    check("model ids exact", set(r["model_id"] for r in l1) == expected_models and set(r["model_id"] for r in l2) == expected_models)
    check("bootstrap array count exact", len(boot.files) == 4 * (4 * 2 + 2 * 2 * len(METRICS)), len(boot.files))
    check("metadata scopes match", [x["scope_id"] for x in meta["scopes"]] == list(scopes) and all(x["n_seeds"] == len(scopes[x["scope_id"]][1]) for x in meta["scopes"]))
    check("scope set exact", set(scopes) == set(r["scope_id"] for r in s1) and set(scopes) == set(r["scope_id"] for r in s2))
    for r in l1 + l2:
        check("finite per-seed " + str(r.get("model_id")) + str(r.get("seed")) + str(r.get("type_name", r.get("subtype"))),
              all(math.isfinite(float(r[k])) for k in (["macro_f1", "accuracy", "auroc", "precision", "recall", "fpr", "balanced_accuracy"] if "macro_f1" in r else ["pred_fake_rate", "type_accuracy"])))
    check("no invalid bootstrap replicate", all(int(r[k]) == 1000 for r in s1 for k in ["pred_fake_rate_valid_replicates", "type_accuracy_valid_replicates"]) and all(int(r[k]) == 1000 for r in s2 for k in [m + "_valid_replicates" for m in METRICS]))
    out = {"passed": len(ERRORS) == 0, "n_checks": len(TESTS), "checks": TESTS, "errors": ERRORS,
           "summary_counts": {"manifest_rows": len(manifest), "type_per_seed_rows": len(l1), "type_summary_rows": len(s1),
                              "subtype_per_seed_rows": len(l2), "subtype_summary_rows": len(s2)}}
    (RESULTS / "E6_final_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not ERRORS:
        write_provenance(meta, manifest)
    print("E6_FINAL_AUDIT", "PASSED" if not ERRORS else "FAILED", "checks", len(TESTS), "errors", len(ERRORS))
    if ERRORS:
        print(json.dumps(ERRORS[:20], ensure_ascii=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
