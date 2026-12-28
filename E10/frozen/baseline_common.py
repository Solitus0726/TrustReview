#!/usr/bin/env python3
# Shared data, metrics, threshold and cluster-bootstrap helpers for E2 and E3.
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


PAPER_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PAPER_ROOT.parents[1]
E1_ROOT = PAPER_ROOT / "E1"
E2_ROOT = PAPER_ROOT / "E2"
E3_ROOT = PAPER_ROOT / "E3"
RAW_DATASET = E1_ROOT / "data" / "dataset0416_rebuttal.csv"
if not RAW_DATASET.exists():
    RAW_DATASET = REPO_ROOT / "Full Experiments" / "code" / "data" / "rebu_reviews" / "dataset0416_rebuttal.csv"
SPLIT_FILE = E1_ROOT / "data" / "e1_split.csv"
RAW_SHA256 = "e102f33b2b5dc1108a48819dc8c55e7e40b009a97cfea6a3fb5b289a19f80bd8"
SPLIT_SHA256 = "bb624008e1b6a8d1bf6d5770f2ac0010667d02f7263c2d874ce3e82338f826a9"
BOOTSTRAP_SEED = 20261216
BOOTSTRAP_REPS = 1000
BOOTSTRAP_OFFSET = 0.01


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(path)


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def canonical_texts(row):
    paper = (row["title"].strip() + "\n\n" + row["abstract"].strip()).strip()
    review = row["review"].replace("\r\n", "\n").replace("\r", "\n").strip()
    return paper, review


def load_inputs(split):
    if split not in ("validation", "test", "train"):
        raise ValueError(split)
    path = PAPER_ROOT / "input" / "e8b_{}.csv".format(split)
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        out = list(csv.DictReader(f))
    for r in out:
        r["row_id"] = int(r["row_id"])
        r["label"] = int(r["label"])
    out.sort(key=lambda x: x["row_id"])
    return out


def ensure_inputs(write=False):
    # Materialize deterministic CSV inputs under E2/inputs and return their manifest.
    import os
    with open(RAW_DATASET, "r", encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    with open(SPLIT_FILE, "r", encoding="utf-8", newline="") as f:
        split_rows = list(csv.DictReader(f))
    manifest = {"dataset_sha256": RAW_SHA256, "split_sha256": SPLIT_SHA256, "paper_text_recipe": "(title.strip() + '\\n\\n' + abstract.strip()).strip()", "review_text_recipe": "normalize CRLF/CR to LF then strip", "splits": {}}
    for split in ("validation", "test"):
        rows = load_inputs(split)
        p = E2_ROOT / "inputs" / f"e2_inputs_{split}.csv"
        if write:
            os.makedirs(p.parent, exist_ok=True)
            tmp = p.with_name(p.name + ".tmp")
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["row_id", "Paper_id", "label", "split", "paper_text", "review_text"])
                w.writeheader()
                w.writerows(rows)
            tmp.replace(p)
        h = hashlib.sha256()
        for r in rows:
            h.update((str(r["row_id"]) + "\t" + r["Paper_id"] + "\t" + str(r["label"]) + "\t" + r["paper_text"] + "\t" + r["review_text"] + "\n").encode("utf-8"))
        split_ids = [int(s["row_id"]) for s in split_rows if s["split"] == split]
        manifest["splits"][split] = {"n": len(rows), "papers": len({r["Paper_id"] for r in rows}), "input_csv": str(p.relative_to(PAPER_ROOT)) if write else None, "input_csv_sha256": sha256_file(p) if write and p.exists() else None, "canonical_content_sha256": h.hexdigest(), "n_empty_abstract": sum(raw[i]["abstract"].strip() == "" for i in split_ids)}
    return manifest


def _confusion(y, pred):
    tp = int(np.sum((y == 1) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    return tp, fn, fp, tn


def metrics_at_threshold(labels, scores, threshold):
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s >= float(threshold)).astype(np.int64)
    tp, fn, fp, tn = _confusion(y, pred)
    f1_pos = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    f1_neg = (2.0 * tn / (2.0 * tn + fn + fp)) if (2 * tn + fn + fp) else 0.0
    return {
        "macro_f1": float((f1_pos + f1_neg) / 2.0),
        "accuracy": float((tp + tn) / len(y)),
        "auroc": float(roc_auc_score(y, s)),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "pred_fake_rate": float((tp + fp) / len(y)),
        "threshold": float(threshold),
    }


def weighted_metrics(labels, scores, threshold, weights):
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    pred = (s >= float(threshold)).astype(np.int64)
    total = float(w.sum())
    acc = float(np.sum(w * (pred == y)) / total)
    tp = float(np.sum(w * (y == 1) * (pred == 1)))
    fn = float(np.sum(w * (y == 1) * (pred == 0)))
    fp = float(np.sum(w * (y == 0) * (pred == 1)))
    tn = float(np.sum(w * (y == 0) * (pred == 0)))
    f1_pos = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    f1_neg = (2.0 * tn / (2.0 * tn + fn + fp)) if (2 * tn + fn + fp) else 0.0
    try:
        auc = float(roc_auc_score(y, s, sample_weight=w))
    except ValueError:
        auc = float("nan")
    return {"macro_f1": float((f1_pos + f1_neg) / 2.0), "accuracy": acc, "auroc": auc}


def threshold_curve(labels, scores):
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    u = np.unique(s)
    cand = [np.nextafter(float(u[0]), -np.inf)]
    if len(u) > 1:
        cand += [float((u[i] + u[i + 1]) / 2.0) for i in range(len(u) - 1)]
    cand.append(np.nextafter(float(u[-1]), np.inf))
    rows = []
    for t in cand:
        m = metrics_at_threshold(y, s, t)
        rows.append({"threshold": float(t), "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"], "macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "pred_fake_rate": m["pred_fake_rate"], "pred_fake_count": m["tp"] + m["fp"]})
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


def bootstrap_weights(inputs):
    papers = sorted({r["Paper_id"] for r in inputs})
    paper_index = {p: i for i, p in enumerate(papers)}
    row_paper = np.asarray([paper_index[r["Paper_id"]] for r in inputs], dtype=np.int64)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    draws = rng.randint(0, len(papers), size=(BOOTSTRAP_REPS, len(papers)))
    mult = np.zeros((BOOTSTRAP_REPS, len(papers)), dtype=np.uint16)
    for b in range(BOOTSTRAP_REPS):
        np.add.at(mult[b], draws[b], 1)
    weights = mult[:, row_paper].astype(np.int32)
    return weights, papers


def percentile_ci(values, alpha=0.05):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    lo, hi = np.quantile(a, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi), int(len(a))


def bootstrap_single(labels, scores, threshold, weights):
    y = np.asarray(labels, dtype=np.int64)
    out = {}
    for b in range(weights.shape[0]):
        w = weights[b]
        m = weighted_metrics(y, scores, threshold, w)
        for k in ("macro_f1", "accuracy", "auroc"):
            out.setdefault(k, []).append(m[k])
    return out


def window_starts(n_tokens, capacity, step):
    if n_tokens <= 0:
        raise ValueError("empty token sequence")
    if n_tokens <= capacity:
        return [0]
    if step <= 0 or step >= capacity:
        raise ValueError("step must satisfy 0 < step < capacity")
    last = n_tokens - capacity
    starts = list(range(0, last + 1, step))
    if starts[-1] != last:
        starts.append(last)
    return starts
