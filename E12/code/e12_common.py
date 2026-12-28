#!/usr/bin/env python3
# Shared helpers for E12 TF-IDF linear text baselines.

import hashlib
import json
import math
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


TASKS = ["original", "reviewcritique_e8b"]
CLASSIFIERS = ["linear_svm", "logistic_regression"]
SEEDS = [0, 1, 2, 3, 4]
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
METRICS = ["accuracy", "macro_f1", "micro_f1", "auroc", "precision", "recall", "fpr"]
BOOT_B = 1000
BOOT_SEED = 20261216


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalize_text(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    return " ".join(text.split())


def build_document(title, abstract, review):
    parts = [normalize_text(title), normalize_text(abstract), normalize_text(review)]
    return " ".join(x for x in parts if x)


def compute_metrics(y_true, y_pred, score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    if len(y_true) != len(y_pred) or len(y_true) != len(score):
        raise ValueError("metric input length mismatch")
    if not np.isfinite(score).all():
        raise ValueError("non-finite score")
    macro = float(f1_score(y_true, y_pred, average="macro", labels=[0, 1], zero_division=0))
    micro = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    auroc = float(roc_auc_score(y_true, score))
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    fpr = float(fp / (fp + tn)) if fp + tn else 0.0
    return {
        "accuracy": accuracy,
        "macro_f1": macro,
        "micro_f1": micro,
        "auroc": auroc,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "selection_score": float((macro + micro) / 2.0),
        "n": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "n_neg": int((1 - y_true).sum()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
