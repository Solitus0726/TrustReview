#!/usr/bin/env python3
"""Shared E8-B data, metrics, and run-file helpers for the four E10 baselines."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score
from sklearn.metrics import recall_score, roc_auc_score


FEATURE_DIM = 5000
CONTEXT = "fixed"
PROTOCOL = "B"
DEFAULT_GRAPH_DIR = Path("/workspace/trustreview/src/trustreview/training/reviewcritique/data/graphs/fixed/B")
DEFAULT_RUNS_ROOT = Path(__file__).resolve().parents[1] / "runs"

SOURCE_REVISIONS = {
    "fame": {
        "repository": "FAME-code/FAME",
        "commit": "9c7d1e6857bfc1c3f3571694db8b9d8a1500727e",
        "entry": "main.py -> fastrp.py::fastrp_wrapper",
    },
    "dmgi": {
        "repository": "pcy1302/DMGI",
        "commit": "06e17067dd919aa87ad5813e8090312a53223a89",
        "entry": "main.py -> models/DMGI.py::DMGI.training -> modeler",
    },
    "gcn": {
        "repository": "tkipf/gcn",
        "commit": "39a4089fe72ad9f055ed6fdb9746abdcfebc4d81",
        "entry": "gcn/train.py -> gcn/models.py::GCN -> GraphConvolution",
    },
    "gat": {
        "repository": "PetarV-/GAT",
        "commit": "5af87e7fce2b90ae1cbd621cd58059036a3c7436",
        "entry": "execute_cora.py -> models/gat.py::GAT -> utils/layers.py::attn_head",
    },
}


@dataclass
class E8Context:
    graph_dir: Path
    meta: dict[str, Any]
    graph_sha256: str
    meta_sha256: str
    paper_count: int
    review_count: int
    x: np.ndarray
    review_labels: np.ndarray
    review_masks: dict[str, np.ndarray]
    p2r_paper: np.ndarray
    p2r_review: np.ndarray

    @property
    def node_count(self) -> int:
        return self.paper_count + self.review_count

    @property
    def target_order(self) -> list[str]:
        return list(self.meta["target_order"])

    @property
    def target_node_base(self) -> int:
        return int(self.meta["target_node_base"])

    def p2r_unified(self) -> tuple[np.ndarray, np.ndarray]:
        # Node order for GCN/GAT/DMGI: papers first, then reviews.
        return self.p2r_paper.astype(np.int64), self.paper_count + self.p2r_review.astype(np.int64)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch_save(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_torch_state(path: Path) -> Any:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def to_cpu(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu(v) for v in obj)
    return obj


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def capture_rng() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().cpu().clone(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [x.detach().cpu().clone() for x in torch.cuda.get_rng_state_all()]
    return state


def restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def optimizer_to(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for value in optimizer.state.values():
        for key, item in value.items():
            if torch.is_tensor(item):
                value[key] = item.to(device)


def load_context(graph_dir: Path, expected_context: str = CONTEXT, expected_protocol: str = PROTOCOL) -> E8Context:
    # DGL is needed only to read the E8 graph snapshot, not for model computation.
    import dgl

    graph_dir = Path(graph_dir)
    graph_path = graph_dir / "graph.bin"
    meta_path = graph_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["context"] == expected_context and meta["protocol"] == expected_protocol, (
        "E10 runner context/protocol does not match the expected context"
    )
    graphs, _ = dgl.load_graphs(str(graph_path))
    assert len(graphs) == 1
    g = graphs[0]
    assert list(g.ntypes) == ["paper", "review"]
    n_paper = int(g.num_nodes("paper"))
    n_review = int(g.num_nodes("review"))
    assert n_paper == int(meta["n_papers"]) and n_review == int(meta["n_reviews"])
    paper_feat = g.nodes["paper"].data["feat"].detach().cpu().numpy()
    review_feat = g.nodes["review"].data["feat"].detach().cpu().numpy()
    assert paper_feat.shape == (n_paper, FEATURE_DIM)
    assert review_feat.ndim == 2 and review_feat.shape[0] == n_review
    assert review_feat.shape[1] >= FEATURE_DIM
    if review_feat.shape[1] != FEATURE_DIM:
        assert review_feat.shape[1] == FEATURE_DIM + 5
    # E10-D1: only the shared graph TF-IDF columns, never M4's five features.
    x = np.empty((n_paper + n_review, FEATURE_DIM), dtype=np.float32)
    x[:n_paper] = paper_feat.astype(np.float32, copy=False)
    x[n_paper:] = review_feat[:, :FEATURE_DIM].astype(np.float32, copy=False)
    del paper_feat, review_feat
    labels = g.nodes["review"].data["label"].detach().cpu().numpy().astype(np.int64)
    masks = {}
    for name in ("train_mask", "val_mask", "test_mask"):
        arr = g.nodes["review"].data[name].detach().cpu().numpy().astype(bool)
        assert arr.shape == (n_review,)
        masks[name] = arr
    for name, key in (("train_mask", "train"), ("val_mask", "val"), ("test_mask", "test")):
        assert int(masks[name].sum()) == int(meta["masks"][key]), (name, int(masks[name].sum()), meta["masks"][key])
    assert masks["val_mask"].sum() and masks["test_mask"].sum()
    assert np.isfinite(x).all()

    hp, hr = g.edges(etype=("paper", "has", "review"))
    about_src, about_dst = g.edges(etype=("review", "about", "paper"))
    hp = hp.detach().cpu().numpy().astype(np.int64)
    hr = hr.detach().cpu().numpy().astype(np.int64)
    about_src = about_src.detach().cpu().numpy().astype(np.int64)
    about_dst = about_dst.detach().cpu().numpy().astype(np.int64)
    # The two relation types must be the two storage directions of one association.
    h_order = np.lexsort((hr, hp))
    a_order = np.lexsort((about_src, about_dst))
    h_keys = hp[h_order] * np.int64(n_review) + hr[h_order]
    a_keys = about_dst[a_order] * np.int64(n_review) + about_src[a_order]
    assert np.array_equal(h_keys, a_keys), "has/about are not transposed copies of one association"
    assert len(np.unique(h_keys)) == len(h_keys) == n_review, "expected one unique paper-review association per review"
    return E8Context(
        graph_dir=graph_dir,
        meta=meta,
        graph_sha256=sha256_file(graph_path),
        meta_sha256=sha256_file(meta_path),
        paper_count=n_paper,
        review_count=n_review,
        x=x,
        review_labels=labels,
        review_masks=masks,
        p2r_paper=hp,
        p2r_review=hr,
    )


def row_l1_normalize_inplace(x: np.ndarray) -> np.ndarray:
    # Official GCN, GAT, and DMGI preprocessing: row-normalize node attributes.
    rowsum = x.sum(axis=1, dtype=np.float64)
    scale = np.zeros_like(rowsum, dtype=np.float64)
    nonzero = rowsum != 0.0
    scale[nonzero] = 1.0 / rowsum[nonzero]
    x *= scale.astype(np.float32)[:, None]
    return x


def make_normalized_adjacency(
    node_count: int,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    self_loop_weight: float,
) -> sp.csr_matrix:
    # Symmetric D^(-1/2) (A + self_loop_weight*I) D^(-1/2), as in official DMGI/GCN.
    eye = np.arange(node_count, dtype=np.int64)
    u = np.concatenate([edge_u.astype(np.int64), eye])
    v = np.concatenate([edge_v.astype(np.int64), eye])
    data = np.concatenate([
        np.ones(len(edge_u), dtype=np.float32),
        np.full(node_count, float(self_loop_weight), dtype=np.float32),
    ])
    adj = sp.coo_matrix((data, (u, v)), shape=(node_count, node_count), dtype=np.float32).tocsr()
    rowsum = np.asarray(adj.sum(axis=1)).ravel().astype(np.float64)
    inv = np.zeros_like(rowsum, dtype=np.float64)
    nonzero = rowsum > 0.0
    inv[nonzero] = np.power(rowsum[nonzero], -0.5)
    degree_inv_sqrt = sp.diags(inv.astype(np.float32))
    adj = (degree_inv_sqrt.dot(adj).dot(degree_inv_sqrt)).tocsr()
    adj.eliminate_zeros()
    return adj.astype(np.float32)


def scipy_coo_to_torch(adj: sp.coo_matrix, device: torch.device) -> torch.Tensor:
    adj = adj.tocoo()
    indices = torch.from_numpy(np.vstack([adj.row, adj.col]).astype(np.int64))
    values = torch.from_numpy(adj.data.astype(np.float32, copy=False))
    out = torch.sparse_coo_tensor(indices, values, size=adj.shape, dtype=torch.float32, device=device)
    return out.coalesce()


def metrics_from_logits(labels: np.ndarray, logits: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] != len(labels) or z.shape[1] != 2:
        raise ValueError("expected logits with shape (n, 2)")
    z = z - z.max(axis=1, keepdims=True)
    prob = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    pred = np.argmax(z, axis=1)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels, pred, average="micro", zero_division=0)),
        "auroc": float(roc_auc_score(labels, prob[:, 1])) if len(np.unique(labels)) == 2 else float("nan"),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "n": int(len(labels)),
        "n_pos": int(labels.sum()),
        "n_neg": int((labels == 0).sum()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return out, prob


def selection_score(metrics: dict[str, float]) -> float:
    return float((metrics["macro_f1"] + metrics["accuracy"]) / 2.0)


def save_test_predictions(
    run_dir: Path,
    ctx: E8Context,
    review_node_ids: np.ndarray,
    logits: np.ndarray,
    prob: np.ndarray,
    labels: np.ndarray,
) -> None:
    review_node_ids = np.asarray(review_node_ids, dtype=np.int64)
    base = ctx.target_node_base
    order = ctx.target_order
    uids = []
    for node_id in review_node_ids:
        j = int(node_id) - base
        if j < 0 or j >= len(order):
            raise ValueError("test review id is not in the E8 target order: {}".format(node_id))
        uids.append(order[j])
    np.savez(
        run_dir / "test_predictions.npz",
        review_uid=np.asarray(uids, dtype=object),
        node_id=review_node_ids,
        logits=np.asarray(logits, dtype=np.float32),
        prob=np.asarray(prob, dtype=np.float32),
        label=np.asarray(labels, dtype=np.int64),
    )


def write_history_csv(path: Path, history: list[dict[str, Any]], fields: list[str]) -> None:
    import csv

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in history:
            writer.writerow(row)
