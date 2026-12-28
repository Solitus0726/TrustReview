#!/usr/bin/env python3
# Evaluate E10 priority baseline results on the fixed E8-B context.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


TRAINABLE = ["fame", "dmgi", "gcn", "gat", "bphgnn", "mecch", "dcmgnn", "sbert"]
DISPLAY = {
    "fame": "FAME", "dmgi": "DMGI", "gcn": "GCN", "gat": "GAT",
    "bphgnn": "BPHGNN", "mecch": "MECCH", "dcmgnn": "DCMGNN（task-adapted）",
    "sbert": "SBERT（frozen MiniLM + task head）",
    "alignscore_large": "AlignScore-large", "dovescore": "DoveScore",
    "cosine": "Cosine-full", "nli": "NLI-sentence-mean",
}
FROZEN_PRIMARY = ["alignscore_large", "dovescore", "cosine", "nli"]
METRICS = ["accuracy", "macro_f1", "micro_f1", "auroc", "precision", "recall", "fpr"]
COUNT_FIELDS = ["n", "n_pos", "n_neg", "tn", "fp", "fn", "tp"]
MAIN = ["accuracy", "macro_f1", "auroc"]
BOOT_B = 1000
BOOT_SEED = 20261216


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def binary_metrics(y, score, pred):
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.int64)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    f1p = 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1n = 2.0 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    acc = (tp + tn) / len(y)
    return {
        "accuracy": float(acc),
        "macro_f1": float((f1p + f1n) / 2.0),
        "micro_f1": float(acc),
        "auroc": float(roc_auc_score(y, score)),
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "n": int(len(y)), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def metrics_at_threshold(y, score, threshold):
    s = np.asarray(score, dtype=np.float64)
    return binary_metrics(y, s, (s >= float(threshold)).astype(np.int64))


def threshold_curve(y, score):
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(score, dtype=np.float64)
    unique = np.unique(s)
    candidates = [float(np.nextafter(float(unique[0]), -np.inf))]
    if len(unique) > 1:
        candidates += [float((unique[i] + unique[i + 1]) / 2.0) for i in range(len(unique) - 1)]
    candidates.append(float(np.nextafter(float(unique[-1]), np.inf)))
    rows = []
    for t in candidates:
        mm = metrics_at_threshold(y, s, t)
        rows.append({"threshold": float(t), "macro_f1": mm["macro_f1"],
                     "accuracy": mm["accuracy"], "tp": mm["tp"], "fp": mm["fp"],
                     "fn": mm["fn"], "tn": mm["tn"]})
    best = rows[0]
    for r in rows[1:]:
        if r["macro_f1"] > best["macro_f1"] + 1e-12:
            best = r
        elif abs(r["macro_f1"] - best["macro_f1"]) <= 1e-12:
            if r["accuracy"] > best["accuracy"] + 1e-12:
                best = r
            elif abs(r["accuracy"] - best["accuracy"]) <= 1e-12 and r["threshold"] > best["threshold"]:
                best = r
    return best, rows


def read_mapping(root, split):
    mapping = pd.DataFrame(read_json(root / "frozen" / "input" / f"e8b_{split}_row_ids.json"))
    assert mapping.row_id.is_unique and len(mapping) == {"train": 266, "validation": 56, "test": 58}[split]
    return mapping


def read_frozen_csv(path, mapping, split):
    df = pd.read_csv(path)
    assert df.row_id.is_unique and len(df) == len(mapping), (path, len(df))
    df = df.set_index("row_id").loc[mapping.row_id.to_numpy()].reset_index()
    assert (df.Paper_id.astype(str).to_numpy() == mapping.paper_uid.astype(str).to_numpy()).all()
    assert (df.split.astype(str).to_numpy() == split).all()
    return df


def load_frozen(root):
    levels = {}
    mapping = {s: read_mapping(root, s) for s in ("train", "validation", "test")}
    specs = {
        "alignscore_large": {"score_field": "fake_score", "validation": root / "frozen/E2/scores/alignscore_validation.csv",
                             "test": root / "frozen/E2/scores/alignscore_test.csv",
                             "train": root / "frozen/E2/scores/alignscore_train.csv"},
        "cosine": {"score_field": "fake_score", "validation": root / "frozen/E3/scores/cosine_full_validation.csv",
                   "test": root / "frozen/E3/scores/cosine_full_test.csv",
                   "train": root / "frozen/E3/scores/cosine_full_train.csv"},
        "nli": {"score_field": "fake_score", "validation": root / "frozen/E3/scores/nli_sentence_validation.csv",
                "test": root / "frozen/E3/scores/nli_sentence_test.csv",
                "train": root / "frozen/E3/scores/nli_sentence_train.csv"},
    }
    for key, sp in specs.items():
        for level in ("train", "validation", "test"):
            path = sp[level]
            df = read_frozen_csv(path, mapping[level], level)
            score = df[sp["score_field"]].astype(float).to_numpy()
            assert np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all()
            levels[(key, level)] = pd.DataFrame({
                "method_key": key, "method": DISPLAY[key], "score_variant": "primary",
                "split": level, "row_id": df.row_id.astype(int),
                "review_uid": mapping[level].review_uid.astype(str),
                "paper_uid": mapping[level].paper_uid.astype(str),
                "label": mapping[level].label.astype(int), "fake_score": score,
            })
    # DoveScore: normalize valid raw API records to fake_score = 1 - total_score.
    doves = {}
    for level in ("train", "validation", "test"):
        p = root / "frozen/E2/scores/dovescore" / f"{level}_primary.jsonl"
        recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        recs = [r for r in recs if r.get("valid") is True]
        ids = [int(r["row_id"]) for r in recs]
        assert len(ids) == len(set(ids)) == len(mapping[level]), (p, len(ids))
        by = {int(r["row_id"]): float(1.0 - float(r["result"]["total_score"])) for r in recs}
        score = np.array([by[i] for i in mapping[level].row_id], dtype=np.float64)
        assert np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all()
        doves[level] = {"n": len(recs), "calls": sum(int(r.get("requests", 0)) for r in recs),
                        "failed_calls": sum(int(r.get("requests_failed", 0)) for r in recs),
                        "returned_models": sorted(set(m for r in recs for m in r.get("returned_models", []))),
                        "reasoning_present": any(r.get("reasoning_content_present") for r in recs),
                        "total_calls": sum(len(r.get("calls", [])) for r in recs)}
        levels[("dovescore", level)] = pd.DataFrame({
            "method_key": "dovescore", "method": DISPLAY["dovescore"], "score_variant": "primary",
            "split": level, "row_id": mapping[level].row_id.astype(int),
            "review_uid": mapping[level].review_uid.astype(str),
            "paper_uid": mapping[level].paper_uid.astype(str),
            "label": mapping[level].label.astype(int), "fake_score": score,
        })
    # Secondary single-window references for Cosine and NLI; not extra baseline methods.
    for key, filekey, disp in [("cosine", "cosine_single", "Cosine-single-window"),
                               ("nli", "nli_single", "NLI-single-window")]:
        for level in ("validation", "test"):
            path = root / "frozen/E3/scores" / f"{filekey}_{level}.csv"
            df = read_frozen_csv(path, mapping[level], level)
            levels[(disp, level)] = pd.DataFrame({
                "method_key": disp, "method": disp, "score_variant": "secondary_single_window",
                "split": level, "row_id": df.row_id.astype(int),
                "review_uid": mapping[level].review_uid.astype(str),
                "paper_uid": mapping[level].paper_uid.astype(str),
                "label": mapping[level].label.astype(int), "fake_score": df.fake_score.astype(float),
            })
    return levels, doves, mapping


def load_trainable(root, mapping):
    test_map = mapping["test"]
    uid_to_paper = dict(zip(test_map.review_uid.astype(str), test_map.paper_uid.astype(str)))
    uid_to_label = dict(zip(test_map.review_uid.astype(str), test_map.label.astype(int)))
    expected = set(uid_to_paper)
    per_seed_rows = []
    preds = {}
    for key in TRAINABLE:
        for seed in range(5):
            rd = root / "runs" / key / "fixed" / "B" / f"seed{seed}"
            assert (rd / "complete.json").exists() and (rd / "result.json").exists(), rd
            rec = read_json(rd / "result.json")
            assert rec["method"] == key and rec["context"] == "fixed" and rec["protocol"] == "B" and rec["seed"] == seed
            z = np.load(rd / "test_predictions.npz", allow_pickle=True)
            assert set(["review_uid", "logits", "prob", "label"]).issubset(set(z.files))
            uid = z["review_uid"].astype(str)
            y = z["label"].astype(np.int64)
            logits = z["logits"].astype(np.float64)
            prob = z["prob"].astype(np.float64)
            assert len(uid) == len(set(uid)) == 58 and set(uid) == expected
            assert np.array_equal(y, np.array([uid_to_label[u] for u in uid]))
            assert np.isfinite(logits).all() and np.isfinite(prob).all()
            pcalc = softmax(logits)
            assert np.max(np.abs(pcalc - prob)) < 2e-6
            mm = binary_metrics(y, pcalc[:, 1], np.argmax(logits, axis=1))
            for k in METRICS:
                delta = abs(mm[k] - float(rec["test"][k]))
                if k == "auroc":
                    assert delta < 0.005, (key, seed, k, mm[k], rec["test"][k])
                else:
                    assert delta < 2e-8, (key, seed, k, mm[k], rec["test"][k])
            for k in COUNT_FIELDS:
                assert int(mm[k]) == int(rec["test"][k]), (key, seed, k)
            o = pd.DataFrame({"review_uid": uid, "label": y, "prob": pcalc[:, 1]})
            o["paper_uid"] = o.review_uid.map(uid_to_paper)
            o["method_key"] = key
            o["method"] = DISPLAY[key]
            o["seed"] = seed
            preds[(key, seed)] = o.sort_values("review_uid").reset_index(drop=True)
            row = {"method_key": key, "method": DISPLAY[key], "seed": seed,
                   "best_epoch": rec.get("best_epoch"), "epochs_completed": rec.get("epochs_completed"),
                   "early_stop": rec.get("early_stop"),
                   "elapsed_seconds": rec.get("elapsed_seconds", rec.get("wall_seconds"))}
            for k in METRICS + COUNT_FIELDS:
                row[k] = rec["test"][k]
            row["auroc_recomputed_from_saved_float32"] = mm["auroc"]
            row["auroc_abs_delta"] = abs(mm["auroc"] - float(rec["test"]["auroc"]))
            per_seed_rows.append(row)
    return pd.DataFrame(per_seed_rows).sort_values(["method_key", "seed"]).reset_index(drop=True), preds


def frozen_selection(levels, mapping, name):
    val = levels[(name, "validation")]
    test = levels[(name, "test")]
    yv, sv = val.label.to_numpy(), val.fake_score.to_numpy(float)
    yt, st = test.label.to_numpy(), test.fake_score.to_numpy(float)
    best, curve = threshold_curve(yv, sv)
    vm = metrics_at_threshold(yv, sv, best["threshold"])
    tm = metrics_at_threshold(yt, st, best["threshold"])
    curve_df = pd.DataFrame(curve)
    curve_df.insert(0, "method_key", name)
    curve_df.insert(1, "method", DISPLAY.get(name, name))
    curve_df["is_selected"] = np.isclose(curve_df.threshold, best["threshold"], rtol=0, atol=0)
    return best, vm, tm, curve_df


def bootstrap_arrays(y, prob, thresholds=None):
    # Return per-replicate metrics for a list of score/prediction columns.
    rows_by_paper = {}
    for paper in sorted(set(paper_ids)):
        rows_by_paper[paper] = np.flatnonzero(paper_ids == paper)
    papers = sorted(rows_by_paper)
    draws = np.random.default_rng(BOOT_SEED).integers(0, len(papers), size=(BOOT_B, len(papers)))
    out = {k: np.zeros(BOOT_B) for k in METRICS}
    for b in range(BOOT_B):
        idx = np.concatenate([rows_by_paper[papers[j]] for j in draws[b]])
        mm = binary_metrics(y[idx], prob[idx], (prob[idx] >= (0.5 if thresholds is None else thresholds[b])).astype(int))
        for k in METRICS:
            out[k][b] = mm[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace/trustreview/src/trustreview/baselines/trainable")
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    levels, doves, mapping = load_frozen(root)
    per_seed, preds = load_trainable(root, mapping)
    per_seed.to_csv(out / "E10_trainable_per_seed.csv", index=False)
    diffs = per_seed[per_seed.auroc_abs_delta > 1e-12]
    audit = {"checked_trainable_runs": int(len(per_seed)),
             "exact_auroc_recomputed_runs": int((per_seed.auroc_abs_delta <= 1e-12).sum()),
             "auroc_mismatch_runs": [
                 {"method_key": str(r.method_key), "seed": int(r.seed),
                  "result_json_auroc": float(r.auroc),
                  "auroc_from_saved_float32_predictions": float(r.auroc_recomputed_from_saved_float32),
                  "abs_delta": float(r.auroc_abs_delta)}
                 for r in diffs.itertuples()],
             "note": "Official per-seed values are result.json produced by the original run from its higher-precision logits. The saved float32 npz probabilities give tiny rank-order changes for a few near ties. All other metric values and confusion counts match on all 40 runs."}
    with open(out / "E10_auroc_precision_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    # Save normalized frozen scores for primary methods only.
    long_parts = []
    for k in FROZEN_PRIMARY:
        for level in ("train", "validation", "test"):
            long_parts.append(levels[(k, level)])
    long = pd.concat(long_parts, ignore_index=True)
    long.to_csv(out / "E10_frozen_scores_long.csv.gz", index=False, compression="gzip")

    # Threshold selection: validation only; then evaluate the frozen test scores at that threshold.
    frows = []
    curves = []
    for k in FROZEN_PRIMARY:
        best, vm, tm, curve = frozen_selection(levels, mapping, k)
        curves.append(curve)
        row = {"method_key": k, "method": DISPLAY[k], "score_variant": "primary",
               "threshold": float(best["threshold"]), "candidate_count": int(len(curve)),
               "n_validation": int(len(levels[(k, "validation")])), "n_test": int(len(levels[(k, "test")]))}
        for m in METRICS + COUNT_FIELDS:
            row["val_" + m] = vm[m]
            row["test_" + m] = tm[m]
        frows.append(row)
    fdf = pd.DataFrame(frows)
    fdf.to_csv(out / "E10_frozen_per_method.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(out / "E10_frozen_threshold_curves.csv", index=False)
    frozen_test_parts = []
    for k in FROZEN_PRIMARY:
        part = levels[(k, "test")].copy()
        thr = float(fdf[fdf.method_key == k].threshold.iloc[0])
        part["threshold"] = thr
        part["pred"] = (part.fake_score.to_numpy(float) >= thr).astype(int)
        frozen_test_parts.append(part)
    pd.concat(frozen_test_parts, ignore_index=True).to_csv(
        out / "E10_frozen_test_predictions.csv", index=False)
    with open(out / "E10_frozen_thresholds.json", "w", encoding="utf-8") as f:
        json.dump({"rule": "maximize validation Macro-F1; tie validation Accuracy; remaining tie larger threshold",
                   "candidate_rule": "midpoints of adjacent distinct validation fake scores plus one threshold beyond each end; predict fake iff fake_score >= threshold",
                   "methods": [{"method_key": r["method_key"], "method": r["method"],
                                "score_field": "fake_score", "threshold": r["threshold"],
                                "candidate_count": r["candidate_count"],
                                "selected_validation_metrics": {m: float(r["val_" + m]) for m in METRICS + COUNT_FIELDS},
                                "n_validation": r["n_validation"], "n_test": r["n_test"]} for r in frows]},
                  f, ensure_ascii=False, indent=2)
    with open(out / "E10_dovescore_audit.json", "w", encoding="utf-8") as f:
        json.dump(doves, f, ensure_ascii=False, indent=2)
    score_specs = {
        "alignscore_large": ["E2/scores/alignscore_train.csv", "E2/scores/alignscore_validation.csv",
                             "E2/scores/alignscore_test.csv"],
        "dovescore": ["E2/scores/dovescore/validation_primary.jsonl",
                      "E2/scores/dovescore/test_primary.jsonl", "E2/scores/dovescore/train_primary.jsonl"],
        "cosine": ["E3/scores/cosine_full_train.csv", "E3/scores/cosine_full_validation.csv",
                   "E3/scores/cosine_full_test.csv"],
        "nli": ["E3/scores/nli_sentence_train.csv", "E3/scores/nli_sentence_validation.csv",
                "E3/scores/nli_sentence_test.csv"],
    }
    config_specs = ["E2/configs/alignscore_large.json", "E3/configs/cosine.json", "E3/configs/nli.json"]
    provenance = {
        "context": "fixed", "protocol": "B", "official_source_root": str(root / "frozen"),
        "n_papers_test": int(pd.unique(mapping["test"].paper_uid.astype(str)).size),
        "n_papers_validation": int(pd.unique(mapping["validation"].paper_uid.astype(str)).size),
        "n_papers_train": int(pd.unique(mapping["train"].paper_uid.astype(str)).size),
        "inputs": {s: {"n": int(len(mapping[s])),
                       "row_id_mapping_sha256": sha256_file(root / "frozen/input" / f"e8b_{s}_row_ids.json"),
                       "csv_sha256": sha256_file(root / "frozen/input" / f"e8b_{s}.csv")}
                   for s in ("train", "validation", "test")},
        "frozen_score_files": [
            {"path": str(root / "frozen" / rel), "sha256": sha256_file(root / "frozen" / rel)}
            for rels in score_specs.values() for rel in rels
        ],
        "config_files": [{"path": str(root / "frozen" / rel),
                          "sha256": sha256_file(root / "frozen" / rel)} for rel in config_specs],
        "model_weights": {
            "alignscore_large": {"sha256": sha256_file(root / "frozen/E2/weights/AlignScore-large.ckpt"),
                                 "evaluation_mode": "nli_sp", "score_field": "fake_score"},
            "dovescore": {"model": "deepseek-flash", "temperature": 0, "thinking": "disabled",
                          "score_field": "fake_score", "validator": doves,
                          "note": "official E2 DoveScore prompt path with E8-B inputs"},
            "cosine": {"model_id": "sentence-transformers/all-MiniLM-L6-v2",
                       "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "variant": "full",
                       "score_field": "fake_score"},
            "nli": {"model_id": "cross-encoder/nli-deberta-v3-base",
                    "revision": "6c749ce3425cd33b46d187e45b92bbf96ee12ec7", "variant": "sentence-mean",
                    "score_field": "fake_score"},
        },
        "bootstrap": {"replicates": BOOT_B, "seed": BOOT_SEED, "cluster": "paper_uid", "method": "resample papers with replacement"},
    }
    with open(out / "E10_frozen_provenance.json", "w", encoding="utf-8") as f:
        json.dump(provenance, f, ensure_ascii=False, indent=2)

    # Secondary single-window references; not counted as extra baseline methods.
    sec_rows = []
    for key, disp in [("cosine", "Cosine-single-window"), ("nli", "NLI-single-window")]:
        best, vm, tm, curve = frozen_selection(levels, mapping, disp)
        row = {"method_key": disp, "method": disp, "threshold": float(best["threshold"]),
               "candidate_count": int(len(curve)), "n_validation": 56, "n_test": 58}
        for m in METRICS + COUNT_FIELDS:
            row["val_" + m] = vm[m]
            row["test_" + m] = tm[m]
        sec_rows.append(row)
    sec = pd.DataFrame(sec_rows)
    sec.to_csv(out / "E10_frozen_secondary.csv", index=False)

    # Bootstrap: paper-cluster draws with seed 20261216, 1000 replicates.
    global paper_ids
    paper_ids = mapping["test"].paper_uid.astype(str).to_numpy()
    assert len(paper_ids) == 58
    boot = {}
    boot_rows = []
    # Trainable: for each replicate average the five seed metrics before taking the percentile interval.
    for k in TRAINABLE:
        p0 = preds[(k, 0)]
        assert p0.review_uid.tolist() == mapping["test"].review_uid.astype(str).tolist()
        z = np.zeros((BOOT_B, len(METRICS)))
        for seed in range(5):
            p = preds[(k, seed)]
            assert p.review_uid.tolist() == p0.review_uid.tolist()
            vals = bootstrap_arrays(p.label.to_numpy(np.int64), p.prob.to_numpy(float))
            for j, m in enumerate(METRICS):
                z[:, j] += vals[m] / 5.0
        for j, m in enumerate(METRICS):
            boot[f"{k}__{m}"] = z[:, j]
            boot_rows.append({"method_key": k, "method": DISPLAY[k], "family": "trainable",
                              "metric": m, "mean": float(per_seed[(per_seed.method_key == k)][m].mean()),
                              "sd": float(per_seed[(per_seed.method_key == k)][m].std(ddof=1)),
                              "n_seeds": 5, "boot_mean": float(z[:, j].mean()),
                              "ci_low": float(np.percentile(z[:, j], 2.5)),
                              "ci_high": float(np.percentile(z[:, j], 97.5)),
                              "threshold": np.nan})
    for k in FROZEN_PRIMARY:
        p = levels[(k, "test")]
        assert p.review_uid.astype(str).tolist() == mapping["test"].review_uid.astype(str).tolist()
        frow = fdf[fdf.method_key == k].iloc[0]
        vals = bootstrap_arrays(p.label.to_numpy(np.int64), p.fake_score.to_numpy(float),
                                thresholds=np.full(BOOT_B, float(frow.threshold)))
        for m in METRICS:
            boot[f"{k}__{m}"] = vals[m]
            boot_rows.append({"method_key": k, "method": DISPLAY[k], "family": "frozen",
                              "metric": m, "mean": float(frow["test_" + m]), "sd": np.nan,
                              "n_seeds": np.nan, "boot_mean": float(vals[m].mean()),
                              "ci_low": float(np.percentile(vals[m], 2.5)),
                              "ci_high": float(np.percentile(vals[m], 97.5)),
                              "threshold": float(frow.threshold)})
    np.savez(out / "E10_bootstrap_values.npz", **boot)
    summary = pd.DataFrame(boot_rows)
    summary.to_csv(out / "E10_summary.csv", index=False)
    summary[summary.metric.isin(MAIN)].to_csv(out / "E10_main_metrics_summary.csv", index=False)

    # Wide main-metric table for the report.
    order = TRAINABLE + FROZEN_PRIMARY
    wide_rows = []
    for k in order:
        is_train = k in TRAINABLE
        g = summary[(summary.method_key == k)]
        rr = {"method_key": k, "method": DISPLAY[k], "family": "trainable" if is_train else "frozen"}
        if not is_train:
            rr["threshold"] = float(fdf[fdf.method_key == k].threshold.iloc[0])
        for m in MAIN:
            x = g[g.metric == m].iloc[0]
            rr[m + "_mean"] = float(x["mean"])
            rr[m + "_sd"] = float(x["sd"]) if not pd.isna(x["sd"]) else np.nan
            rr[m + "_ci_low"] = float(x.ci_low)
            rr[m + "_ci_high"] = float(x.ci_high)
        wide_rows.append(rr)
    pd.DataFrame(wide_rows).to_csv(out / "E10_main_table_wide.csv", index=False)
    print("E10_EVAL_OK", len(per_seed), len(long), len(summary), flush=True)


if __name__ == "__main__":
    main()
