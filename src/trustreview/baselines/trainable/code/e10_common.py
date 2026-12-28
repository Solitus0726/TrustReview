#!/usr/bin/env python3
"""Shared, dependency-light helpers for E10 priority baselines.

This module is intentionally compatible with the Python 3.8 environment used
for the old DGL baselines.  It does not import DGL or sentence-transformers.
"""

import csv
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


SEEDS = (0, 1, 2, 3, 4)
ALLOWED_CONTEXTS = {("fixed", "B"), ("original_fixed", "original")}
CODE_DIR = Path(__file__).resolve().parent
E10_ROOT = CODE_DIR.parent
STAGE_ROOT = E10_ROOT.parent
E8_ROOT = STAGE_ROOT / "E8"
DEFAULT_GRAPH = E8_ROOT / "data" / "graphs" / "fixed" / "B" / "graph.bin"
DEFAULT_META = DEFAULT_GRAPH.with_name("meta.json")
DEFAULT_MANIFEST = E8_ROOT / "data" / "E8_assignment_manifest.csv"
DEFAULT_SOURCE_CSV = Path("/workspace/trustreview/src/trustreview/training/main_reference/inputs/dataset0416_rebuttal.csv")
DEFAULT_SOURCE_SPLIT = Path("/workspace/trustreview/src/trustreview/training/main_reference/inputs/e1_split.csv")
DEFAULT_TARGET_TEXTS = Path("/workspace/trustreview/src/trustreview/analysis/zero_shot_reviewcritique/work/E7_external_texts.jsonl")


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_context(meta):
    pair = (meta.get("context"), meta.get("protocol"))
    if pair not in ALLOWED_CONTEXTS:
        raise ValueError("E10 runner only accepts E8 fixed/B or original_fixed/original")
    return pair


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(tmp), str(path))


def to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {key: to_cpu(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [to_cpu(value) for value in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu(value) for value in obj)
    return obj


def torch_load(path, map_location="cpu"):
    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:
        # torch 1.10 has no weights_only keyword.
        return torch.load(str(path), map_location=map_location)


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    try:
        with open(tmp, "wb") as handle:
            torch.save(obj, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_savez(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    try:
        with open(tmp, "wb") as handle:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def capture_rng():
    cuda_states = []
    if torch.cuda.is_available():
        cuda_states = [state.cpu().clone() for state in torch.cuda.get_rng_state_all()]
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
        "cuda": cuda_states,
    }


def restore_rng(rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng.get("cuda"):
        torch.cuda.set_rng_state_all(rng["cuda"])


def _stable_sigmoid(values):
    values = np.asarray(values, dtype=np.float64)
    result = np.empty_like(values)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


def logits_to_prob(logits):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        return _stable_sigmoid(logits)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def scalar_logit_to_two(logit):
    logit = np.asarray(logit, dtype=np.float32).reshape(-1)
    return np.stack((-0.5 * logit, 0.5 * logit), axis=1).astype(np.float32)


def binary_metrics(labels, logits):
    """Binary metrics in the same layout as E8's evaluate_e8.metric_dict."""
    from sklearn.metrics import (
        accuracy_score, confusion_matrix, f1_score, precision_score,
        recall_score, roc_auc_score,
    )

    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    logits = np.asarray(logits, dtype=np.float64)
    prob = logits_to_prob(logits)
    if logits.ndim == 1:
        score = prob
        # Match argmax([-z/2, z/2]) used in the saved two-logit predictions.
        pred = (score > 0.5).astype(np.int64)
    else:
        score = prob[:, 1]
        pred = logits.argmax(axis=1).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "auroc": float(roc_auc_score(y, score)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int((y == 0).sum()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def selection_score(metrics):
    return float((metrics["macro_f1"] + metrics["micro_f1"]) / 2.0)


def write_history_csv(path, history):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    fields = []
    for row in history:
        for key in row:
            if key not in fields:
                fields.append(key)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)
    os.replace(str(tmp), str(path))


def target_uids(meta, review_node_ids):
    base = int(meta["target_node_base"])
    order = meta["target_order"]
    result = []
    for node_id in review_node_ids:
        node_id = int(node_id)
        offset = node_id - base
        if offset < 0 or offset >= len(order):
            raise ValueError("target prediction outside target node block: %d" % node_id)
        result.append(str(order[offset]))
    return result


def save_test_predictions(path, node_ids, review_uid, labels, logits):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError("expected two-class logits")
    prob = logits_to_prob(logits).astype(np.float32)
    np.savez(
        str(path),
        review_uid=np.asarray(review_uid).astype(str),
        node_id=np.asarray(node_ids, dtype=np.int64),
        logits=logits,
        prob=prob,
        label=np.asarray(labels, dtype=np.int64),
    )


def finalize_run(run_dir, result, history, state_name="state.pt"):
    run_dir = Path(run_dir)
    write_history_csv(run_dir / "history.csv", history)
    result = dict(result)
    result["run_dir"] = str(run_dir)
    state_path = run_dir / state_name
    if state_path.exists():
        result["state_sha256"] = sha256_file(state_path)
    write_json_atomic(run_dir / "result.json", result)
    write_json_atomic(
        run_dir / "complete.json",
        {"complete": True, "result": str(run_dir / "result.json")},
    )
