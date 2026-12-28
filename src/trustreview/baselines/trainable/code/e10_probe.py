#!/usr/bin/env python3
"""The shared frozen-representation L2 logistic probe for FAME and DMGI."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from e10_four_common import metrics_from_logits, selection_score


# Predeclared common grid. Both methods use the same rows, scaler, solver, and rule.
PROBE_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def fit_unified_probe(
    review_embeddings: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    emb = np.asarray(review_embeddings, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)
    if emb.ndim != 2 or emb.shape[0] != len(y):
        raise ValueError("review embeddings must have shape (review_count, dim)")
    if not (len(train_idx) and len(val_idx) and len(test_idx)):
        raise ValueError("all three review splits must be nonempty")
    if not np.isfinite(emb).all():
        raise ValueError("non-finite upstream review embedding")

    # Fit the shared scaler on training reviews only. Validation labels select C;
    # test rows are not transformed or read until after the fit is locked.
    mean = emb[train_idx].mean(axis=0, dtype=np.float64)
    scale = emb[train_idx].std(axis=0, dtype=np.float64)
    scale[scale < 1e-12] = 1.0
    xtr = (emb[train_idx] - mean) / scale
    xva = (emb[val_idx] - mean) / scale
    ytr = y[train_idx]
    yva = y[val_idx]

    candidates: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for c_value in PROBE_C_GRID:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf = LogisticRegression(
                C=float(c_value),
                penalty="l2",
                solver="lbfgs",
                max_iter=5000,
                tol=1e-6,
                random_state=int(seed),
                fit_intercept=True,
            )
            clf.fit(xtr, ytr)
        d_val = np.asarray(clf.decision_function(xva), dtype=np.float64).ravel()
        val_logits = np.column_stack([-0.5 * d_val, 0.5 * d_val])
        val_metrics, val_prob = metrics_from_logits(yva, val_logits)
        val_ll = float(log_loss(yva, val_prob[:, 1], labels=[0, 1]))
        val_score = selection_score(val_metrics)
        row = {
            "C": float(c_value),
            "val_score": float(val_score),
            "val_log_loss": float(val_ll),
            "n_iter": int(np.max(clf.n_iter_)),
            "val": val_metrics,
        }
        candidates.append(row)
        # Primary: validation (Macro-F1 + Accuracy)/2. Ties: lower val log-loss,
        # then smaller C. All rules were fixed before any target test access.
        key = (-val_score, val_ll, float(c_value))
        if best is None or key < best["key"]:
            best = {"key": key, "C": float(c_value), "clf": clf, "val": val_metrics}

    assert best is not None
    clf = best["clf"]
    # The test split is evaluated once, after C has been locked.
    xte = (emb[test_idx] - mean) / scale
    d_test = np.asarray(clf.decision_function(xte), dtype=np.float64).ravel()
    test_logits = np.column_stack([-0.5 * d_test, 0.5 * d_test])
    test_metrics, test_prob = metrics_from_logits(y[test_idx], test_logits)
    probe_state = {
        "C": float(best["C"]),
        "mean": mean,
        "scale": scale,
        "coef": clf.coef_.copy(),
        "intercept": clf.intercept_.copy(),
    }
    return {
        "selected_C": float(best["C"]),
        "candidates": candidates,
        "val": best["val"],
        "test": test_metrics,
        "test_logits": test_logits,
        "test_prob": test_prob,
        "test_label": y[test_idx],
        "probe_state": probe_state,
        "classification_rule": "max validation (Macro-F1+Accuracy)/2; tie lower log-loss then smaller C",
    }


def save_probe_artifacts(run_dir, result: dict[str, Any]) -> None:
    import numpy as np

    state = result["probe_state"]
    np.savez(
        run_dir / "probe.npz",
        C=np.asarray(state["C"], dtype=np.float64),
        mean=state["mean"],
        scale=state["scale"],
        coef=state["coef"],
        intercept=state["intercept"],
    )
