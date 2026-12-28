#!/usr/bin/env python3
"""E10 FAME adapter: official FAME/FastRP core with unsupervised fixed weights."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.random_projection import SparseRandomProjection

from e10_four_common import E8Context, FEATURE_DIM


FAME_CONFIG: dict[str, Any] = {
    "method_variant": "FAME official training-free FastRP core, fixed equal weights",
    "dim": 200,
    "q": 3,
    "projection_method": "sparse",
    "input_matrix": "trans",
    "feature_similarity": False,
    "adj_weight": [1.0],
    "weights": [1.0, 1.0, 1.0],
    "self_loop_weight": 0.0,
    "feature_preprocessing": "raw shared TF-IDF, as official feature_similarity=False path",
    "seed_usage": "SparseRandomProjection(random_state=seed); seed 0..4 fixes the upstream draw",
    "official_fixed_random_state": 7,
    "official_training": "none (training-free random projection), no learning rate",
}


def fame_full_embedding(ctx: E8Context, seed: int) -> np.ndarray:
    """Return the N x 200 FAME representation using only X and the graph.

    This follows FAME's official fastrp_projection/fastrp_merge path. The main
    script's Optuna loop is deliberately not used because it selects weights by
    supervised link-prediction metrics. Here the weights are fixed and nonzero.
    """
    n = ctx.node_count
    # Official adj_matrix_weight_merge(A, [adj_weight]) symmetrizes once. Pass
    # only paper->review so has/about cannot be counted as two channels.
    u, v = ctx.p2r_unified()
    edges = np.full(len(u), float(FAME_CONFIG["adj_weight"][0]), dtype=np.float32)
    adj = sp.coo_matrix((edges, (u, v)), shape=(n, n), dtype=np.float32).tocsr()
    merged = (adj + adj.transpose()).tocsr()
    del adj
    # Official input_matrix='trans' normalization for every power, including 1.
    rowsum = np.asarray(merged.sum(axis=1)).reshape(-1).astype(np.float64)
    colsum = np.asarray(merged.sum(axis=0)).reshape(-1).astype(np.float64)
    total = rowsum + colsum
    inv = np.ones_like(total, dtype=np.float64)
    nonzero = total > 0.0
    inv[nonzero] = 1.0 / total[nonzero]
    degree_inv = sp.diags(inv)
    del rowsum, colsum, total

    # Only the projection matrix is random. random_state=seed replaces the
    # official hard-coded 7 so seed 0..4 produces five reproducible upstream draws.
    transformer = SparseRandomProjection(
        n_components=int(FAME_CONFIG["dim"]),
        random_state=int(seed),
        dense_output=True,
    )
    x = np.asarray(ctx.x, dtype=np.float32)
    if x.shape[1] != FEATURE_DIM:
        raise ValueError("unexpected shared feature width")
    transformer.fit(x)
    cur = np.asarray(transformer.transform(x), dtype=np.float64)
    del x
    cur = degree_inv.dot(merged.dot(cur))
    powers = [cur]
    for _ in range(1, int(FAME_CONFIG["q"])):
        cur = degree_inv.dot(merged.dot(cur))
        powers.append(cur)
    weights = FAME_CONFIG["weights"]
    assert len(weights) == len(powers)
    out = np.zeros_like(powers[0], dtype=np.float64)
    for part, weight in zip(powers, weights):
        out += float(weight) * part
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite FAME embedding")
    return out


def fame_review_embedding(ctx: E8Context, seed: int) -> np.ndarray:
    full = fame_full_embedding(ctx, seed)
    return np.asarray(full[ctx.paper_count:], dtype=np.float64)
