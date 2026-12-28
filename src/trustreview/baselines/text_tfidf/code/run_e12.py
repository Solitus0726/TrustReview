#!/usr/bin/env python3
# Fit and select E12 TF-IDF linear baselines on validation, then evaluate locked configs on test.

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

for _env in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ.setdefault(_env, "1")

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from e12_common import (
    C_GRID,
    SEEDS,
    build_document,
    compute_metrics,
    read_json,
    sha256_file,
    write_json,
)


def make_vectorizer(cfg):
    p = cfg["tfidf"]
    return TfidfVectorizer(
        lowercase=bool(p["lowercase"]),
        analyzer=p["analyzer"],
        ngram_range=tuple(p["ngram_range"]),
        min_df=p["min_df"],
        max_df=p["max_df"],
        sublinear_tf=bool(p["sublinear_tf"]),
        max_features=p["max_features"],
        norm=p["norm"],
        use_idf=bool(p["use_idf"]),
        smooth_idf=bool(p["smooth_idf"]),
        stop_words=p["stop_words"],
    )


def load_texts(repo_root, e12_root, source_csv, target_texts):
    examples = pd.read_csv(e12_root / "data" / "E12_examples.csv", keep_default_na=False)
    src = pd.read_csv(source_csv, keep_default_na=False)
    with open(target_texts, "r", encoding="utf-8") as f:
        target_rows = [json.loads(x) for x in f if x.strip()]
    target = {str(x["review_uid"]): x for x in target_rows}
    if len(examples) != 14127 or len(src) != 13747 or len(target) != 380:
        raise ValueError("unexpected input row counts")
    texts = []
    for row in examples.itertuples(index=False):
        if row.origin == "source":
            s = src.iloc[int(row.source_row_id)]
            text = build_document(s["title"], s["abstract"], s["review"])
        else:
            t = target[str(row.review_uid)]
            if str(t["paper_uid"]) != str(row.paper_uid):
                raise ValueError("paper uid mismatch for " + str(row.review_uid))
            text = build_document(t["title"], t["abstract"], t["review_text"])
        if not text:
            raise ValueError("empty text at " + str(row.example_index))
        texts.append(text)
    return examples, texts


def build_features(e12_root, cfg, examples, texts, source_csv, target_texts, force=False):
    art = e12_root / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    contexts = read_json(e12_root / "data" / "E12_contexts.json")
    labels = examples["label"].to_numpy(dtype=np.int64)
    audits = {}
    for task in cfg["tasks"]:
        c = contexts[task]
        vec_path = art / f"{task}_vectorizer.joblib"
        data_path = art / f"{task}_matrices.npz"
        audit_path = art / f"{task}_feature_audit.json"
        if (not force) and vec_path.exists() and data_path.exists() and audit_path.exists():
            audits[task] = read_json(audit_path)
            print("FEATURES_CACHED", task, flush=True)
            continue
        train_idx = np.asarray(c["train"], dtype=np.int64)
        val_idx = np.asarray(c["validation"], dtype=np.int64)
        test_idx = np.asarray(c["test"], dtype=np.int64)
        if task == "reviewcritique_e8b" and len(train_idx) != 9814:
            raise ValueError("ReviewCritique train context must be 9814")
        t0 = time.time()
        vec = make_vectorizer(cfg)
        x_train = vec.fit_transform([texts[i] for i in train_idx])
        x_val = vec.transform([texts[i] for i in val_idx])
        x_test = vec.transform([texts[i] for i in test_idx])
        fit_seconds = float(time.time() - t0)
        if x_train.shape[0] != len(train_idx) or x_val.shape[0] != len(val_idx) or x_test.shape[0] != len(test_idx):
            raise ValueError("feature row count mismatch")
        if x_train.shape[1] != x_val.shape[1] or x_train.shape[1] != x_test.shape[1]:
            raise ValueError("feature vocabulary mismatch")
        if x_train.shape[1] > int(cfg["tfidf"]["max_features"]):
            raise ValueError("vocab exceeds max_features")
        joblib.dump(vec, vec_path, compress=3)
        np.savez_compressed(
            data_path,
            train_data=x_train.data, train_indices=x_train.indices, train_indptr=x_train.indptr,
            val_data=x_val.data, val_indices=x_val.indices, val_indptr=x_val.indptr,
            test_data=x_test.data, test_indices=x_test.indices, test_indptr=x_test.indptr,
            train_shape=np.asarray(x_train.shape, dtype=np.int64), val_shape=np.asarray(x_val.shape, dtype=np.int64),
            test_shape=np.asarray(x_test.shape, dtype=np.int64),
            train_label=labels[train_idx], val_label=labels[val_idx], test_label=labels[test_idx],
            train_index=train_idx, val_index=val_idx, test_index=test_idx,
        )
        rec = {
            "task": task,
            "n_train": int(x_train.shape[0]), "n_validation": int(x_val.shape[0]), "n_test": int(x_test.shape[0]),
            "n_features": int(x_train.shape[1]),
            "nnz_train": int(x_train.nnz), "nnz_validation": int(x_val.nnz), "nnz_test": int(x_test.nnz),
            "density_train": float(x_train.nnz / (x_train.shape[0] * x_train.shape[1])),
            "fit_seconds": fit_seconds,
            "vectorizer": cfg["tfidf"],
            "vectorizer_artifact_sha256": sha256_file(vec_path),
            "train_label_counts": {"0": int(len(train_idx) - labels[train_idx].sum()), "1": int(labels[train_idx].sum())},
            "features_sorted_sha256": simple_vocab_sha(vec),
        }
        write_json(audit_path, rec)
        audits[task] = rec
        print("FEATURES_OK", task, x_train.shape, x_train.nnz, fit_seconds, flush=True)
    return audits


def simple_vocab_sha(vec):
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(vec.vocabulary_.items(), key=lambda kv: kv[1]):
        h.update((str(k) + "\t" + str(int(v)) + "\n").encode("utf-8"))
    return h.hexdigest()


def load_matrix(e12_root, task):
    z = np.load(e12_root / "artifacts" / f"{task}_matrices.npz")
    def csc(prefix):
        shape = tuple(int(x) for x in z[prefix + "_shape"])
        return sp.csr_matrix((z[prefix + "_data"], z[prefix + "_indices"], z[prefix + "_indptr"]), shape=shape)
    return csc("train"), csc("val"), csc("test"), z["train_label"], z["val_label"], z["test_label"], z["train_index"], z["val_index"], z["test_index"]


def model_from_config(cfg, classifier, c, seed):
    p = cfg["classifiers"][classifier]
    if classifier == "linear_svm":
        return LinearSVC(penalty=p["penalty"], loss=p["loss"], dual=p["dual"], C=float(c),
                         fit_intercept=p["fit_intercept"], max_iter=p["max_iter"], tol=p["tol"],
                         class_weight=p["class_weight"], random_state=int(seed))
    if classifier == "logistic_regression":
        # sklearn 1.10 replaced the inverse-strength C API with alpha = 1 / C.
        return LogisticRegression(alpha=1.0 / float(c), l1_ratio=p["l1_ratio"], solver=p["solver"],
                                  fit_intercept=p["fit_intercept"], max_iter=p["max_iter"], tol=p["tol"],
                                  class_weight=p["class_weight"], random_state=int(seed))
    raise ValueError("unknown classifier " + classifier)


def _n_iter_value(clf):
    v = getattr(clf, "n_iter_", None)
    if v is None:
        return None
    a = np.asarray(v).ravel()
    return int(a.max()) if a.size else None


def score_and_capture(clf, X, labels, classifier):
    labels = np.asarray(labels, dtype=np.int64)
    if classifier == "linear_svm":
        score = np.asarray(clf.decision_function(X), dtype=np.float64).ravel()
        pred = (score >= 0.0).astype(np.int64)
        score_type = "decision_function"
    else:
        if list(map(int, clf.classes_)) != [0, 1]:
            raise ValueError("unexpected LogisticRegression classes")
        prob = np.asarray(clf.predict_proba(X), dtype=np.float64)[:, 1]
        score = prob
        pred = (prob >= 0.5).astype(np.int64)
        score_type = "prob1"
    mm = compute_metrics(labels, pred, score)
    return mm, pred, score, score_type


def fit_validation_one(task, classifier, c, seed, Xtr, ytr, Xval, yval, cfg):
    t0 = time.time()
    clf = model_from_config(cfg, classifier, c, seed)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        clf.fit(Xtr, ytr)
        conv = [str(w.message) for w in ws if "converge" in str(w.message).lower() or "convergence" in str(w.message).lower()]
    mm, pred, score, score_type = score_and_capture(clf, Xval, yval, classifier)
    return {
        "stage": "validation", "task": task, "classifier": classifier, "C": float(c), "seed": int(seed),
        "metrics": mm, "fit_seconds": float(time.time() - t0), "n_iter": _n_iter_value(clf),
        "convergence_warnings": conv, "score_type": score_type, "n_train": int(Xtr.shape[0]),
        "n_validation": int(Xval.shape[0]), "n_features": int(Xtr.shape[1]),
    }


def fit_test_one(task, classifier, c, seed, Xtr, ytr, Xtest, ytest, cfg):
    t0 = time.time()
    clf = model_from_config(cfg, classifier, c, seed)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        clf.fit(Xtr, ytr)
        conv = [str(w.message) for w in ws if "converge" in str(w.message).lower() or "convergence" in str(w.message).lower()]
    mm, pred, score, score_type = score_and_capture(clf, Xtest, ytest, classifier)
    return {
        "stage": "test", "task": task, "classifier": classifier, "C": float(c), "seed": int(seed),
        "metrics": mm, "fit_seconds": float(time.time() - t0), "n_iter": _n_iter_value(clf),
        "convergence_warnings": conv, "score_type": score_type, "n_train": int(Xtr.shape[0]),
        "n_test": int(Xtest.shape[0]), "n_features": int(Xtr.shape[1]),
        "pred": [int(v) for v in pred], "score": [float(v) for v in score],
    }


def path_for(e12_root, stage, task, classifier, c=None, seed=None):
    root = e12_root / "runs" / stage / task / classifier
    if stage == "validation":
        return root / f"C_{c:g}" / f"seed_{int(seed)}.json"
    return root / f"seed_{int(seed)}.json"


def load_existing(paths):
    out = {}
    for p in paths:
        if p.exists():
            out[str(p)] = read_json(p)
    return out


def run_jobs(e12_root, specs, worker, data, cfg, jobs):
    # specs: list of dicts containing task/classifier and path
    pending = [s for s in specs if not s["path"].exists()]
    print("JOBS_TOTAL", len(specs), "PENDING", len(pending), "WORKERS", jobs, flush=True)
    done = 0
    if not pending:
        return
    with ThreadPoolExecutor(max_workers=int(jobs)) as ex:
        futs = {}
        for s in pending:
            task, classifier, c, seed = s["task"], s["classifier"], s["c"], s["seed"]
            Xtr, ytr, Xev, yev = data[task]["train"], data[task]["ytrain"], data[task]["eval"], data[task]["yeval"]
            futs[ex.submit(worker, task, classifier, c, seed, Xtr, ytr, Xev, yev, cfg)] = s
        for fut in as_completed(futs):
            s = futs[fut]
            rec = fut.result()
            write_json(s["path"], rec)
            done += 1
            mm = rec["metrics"]
            print("JOB_OK", rec["stage"], s["task"], s["classifier"], "C=" + str(s["c"]), "seed=" + str(s["seed"]),
                  "macro_f1=" + format(mm["macro_f1"], ".6f"), "acc=" + format(mm["accuracy"], ".6f"),
                  "auroc=" + format(mm["auroc"], ".6f"), "sec=" + format(rec["fit_seconds"], ".1f"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e12-root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--repo-root", default="/workspace/trustreview")
    ap.add_argument("--source-csv", default="/workspace/trustreview/src/trustreview/training/main_reference/inputs/dataset0416_rebuttal.csv")
    ap.add_argument("--target-texts", default="/workspace/trustreview/src/trustreview/analysis/zero_shot_reviewcritique/work/E7_external_texts.jsonl")
    ap.add_argument("--stage", choices=["features", "validation", "test", "all"], default="all")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force-features", action="store_true")
    args = ap.parse_args()
    e12_root = Path(args.e12_root)
    (e12_root / "results").mkdir(parents=True, exist_ok=True)
    cfg = read_json(e12_root / "configs" / "E12_config.json")
    contexts = read_json(e12_root / "data" / "E12_contexts.json")
    examples, texts = load_texts(Path(args.repo_root), e12_root, args.source_csv, args.target_texts)

    if args.stage in ["features", "all"]:
        audits = build_features(e12_root, cfg, examples, texts, args.source_csv, args.target_texts, args.force_features)
        print("FEATURE_AUDIT", json.dumps(audits, ensure_ascii=False), flush=True)

    # Data for fit loops.
    data = {}
    for task in cfg["tasks"]:
        Xtr, Xval, Xtest, ytr, yval, ytest, itr, ival, itest = load_matrix(e12_root, task)
        if len(ytr) != Xtr.shape[0] or len(yval) != Xval.shape[0] or len(ytest) != Xtest.shape[0]:
            raise ValueError("matrix/label shape mismatch for " + task)
        data[task] = {"train": Xtr, "validation": Xval, "test": Xtest}
        data[task]["ytrain"], data[task]["yvalidation"], data[task]["ytest"] = ytr, yval, ytest
        data[task]["train_index"], data[task]["val_index"], data[task]["test_index"] = itr, ival, itest

    if args.stage in ["validation", "all"]:
        specs = []
        for task in cfg["tasks"]:
            for classifier in ["linear_svm", "logistic_regression"]:
                for c in cfg["C_grid"]:
                    for seed in cfg["seeds"]:
                        specs.append({"task": task, "classifier": classifier, "c": float(c), "seed": int(seed),
                                      "path": path_for(e12_root, "validation", task, classifier, c, seed)})
        # Worker receives validation matrices in the same "eval" fields.
        valdata = {}
        for task in cfg["tasks"]:
            valdata[task] = {"train": data[task]["train"], "ytrain": data[task]["ytrain"],
                             "eval": data[task]["validation"], "yeval": data[task]["yvalidation"]}
        run_jobs(e12_root, specs, fit_validation_one, valdata, cfg, args.jobs)
        rows = []
        for s in specs:
            rec = read_json(s["path"])
            m = rec["metrics"]
            rows.append({"task": s["task"], "classifier": s["classifier"], "C": s["c"], "seed": s["seed"],
                         **{k: m[k] for k in ["accuracy", "macro_f1", "micro_f1", "auroc", "selection_score", "precision", "recall", "fpr", "n", "n_pos", "n_neg", "tn", "fp", "fn", "tp"]},
                         "fit_seconds": rec["fit_seconds"], "n_iter": rec["n_iter"], "warnings": len(rec["convergence_warnings"])})
        grid = pd.DataFrame(rows).sort_values(["task", "classifier", "C", "seed"])
        grid.to_csv(e12_root / "results" / "E12_validation_grid.csv", index=False)
        summ = grid.groupby(["task", "classifier", "C"], as_index=False).agg(
            mean_selection_score=("selection_score", "mean"), sd_selection_score=("selection_score", "std"),
            mean_accuracy=("accuracy", "mean"), mean_macro_f1=("macro_f1", "mean"),
            mean_micro_f1=("micro_f1", "mean"), mean_auroc=("auroc", "mean"), n_seeds=("seed", "nunique"))
        selected = {}
        for (task, classifier), g in summ.groupby(["task", "classifier"]):
            # maximum mean score, then smaller C (stronger regularization)
            g2 = g.sort_values(["mean_selection_score", "C"], ascending=[False, True])
            top = g2.iloc[0]
            selected.setdefault(task, {})[classifier] = {
                "selected_C": float(top.C), "mean_selection_score": float(top.mean_selection_score),
                "all_C": [{"C": float(r.C), "mean_selection_score": float(r.mean_selection_score),
                           "sd_selection_score": float(r.sd_selection_score)} for r in g2.itertuples(index=False)],
            }
        selected["_meta"] = {"selection_score": "(macro_f1 + micro_f1) / 2", "tie": "smaller_C",
                             "selection_sources": "validation only", "grid_rows": int(len(grid))}
        write_json(e12_root / "results" / "E12_selected_configs.json", selected)
        summ["is_selected"] = False
        for task in selected:
            if task == "_meta":
                continue
            for clf in ["linear_svm", "logistic_regression"]:
                C = selected[task][clf]["selected_C"]
                summ.loc[(summ.task == task) & (summ.classifier == clf) & (np.isclose(summ.C, C)), "is_selected"] = True
        summ.to_csv(e12_root / "results" / "E12_validation_summary.csv", index=False)
        print("SELECTION", json.dumps({t: {c: selected[t][c]["selected_C"] for c in ["linear_svm", "logistic_regression"]} for t in cfg["tasks"]}), flush=True)

    if args.stage in ["test", "all"]:
        sel_path = e12_root / "results" / "E12_selected_configs.json"
        if not sel_path.exists():
            raise FileNotFoundError("selection must exist before test")
        sel = read_json(sel_path)
        specs = []
        for task in cfg["tasks"]:
            for classifier in ["linear_svm", "logistic_regression"]:
                c = float(sel[task][classifier]["selected_C"])
                for seed in cfg["seeds"]:
                    specs.append({"task": task, "classifier": classifier, "c": c, "seed": int(seed),
                                  "path": path_for(e12_root, "test", task, classifier, seed=seed)})
        testdata = {}
        for task in cfg["tasks"]:
            testdata[task] = {"train": data[task]["train"], "ytrain": data[task]["ytrain"],
                              "eval": data[task]["test"], "yeval": data[task]["ytest"]}
        run_jobs(e12_root, specs, fit_test_one, testdata, cfg, args.jobs)
        print("TEST_JOBS_DONE", flush=True)


if __name__ == "__main__":
    main()
