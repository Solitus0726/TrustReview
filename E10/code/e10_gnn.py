#!/usr/bin/env python3
"""Faithful PyTorch reimplementations of the official GCN and GAT node classifiers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e10_four_common import E8Context, FEATURE_DIM, SOURCE_REVISIONS, atomic_torch_save
from e10_four_common import atomic_write_json, capture_rng, load_torch_state, make_normalized_adjacency
from e10_four_common import metrics_from_logits, optimizer_to, resolve_device, restore_rng
from e10_four_common import row_l1_normalize_inplace, save_test_predictions, scipy_coo_to_torch
from e10_four_common import selection_score, to_cpu, write_history_csv


GCN_CONFIG: dict[str, Any] = {
    "hidden1": 16,
    "num_layers": 2,
    "dropout": 0.5,
    "learning_rate": 0.01,
    "weight_decay": 0.0005,
    "num_epochs": 200,
    "patience": 10,
    "bias": False,
    "feature_preprocessing": "official row-L1 normalization of the shared 5000 columns",
    "adjacency": "undirected paper-review union + I, symmetric degree normalization",
    "weight_decay_scope": "first GraphConvolution layer weights only (official GCN._loss)",
    "selection": "best target-validation (Macro-F1+Accuracy)/2, patience counter, checkpoint restored",
}


GAT_CONFIG: dict[str, Any] = {
    "hidden_units_per_head": [8],
    "num_heads": [8, 1],
    "num_epochs": 100000,
    "learning_rate": 0.005,
    "l2_coef": 0.0005,
    "patience": 100,
    "residual": False,
    "activation": "elu",
    "negative_slope": 0.2,
    "feature_dropout": 0.6,
    "attention_dropout": 0.6,
    "feature_preprocessing": "official row-L1 normalization of the shared 5000 columns",
    "adjacency": "undirected paper-review union + I; masked attention uses only these edges",
    "weight_decay_scope": "all trainable variables (effective official BaseGAttN.training rule)",
    "selection": "best target-validation (Macro-F1+Accuracy)/2, patience counter, checkpoint restored",
}


class GCNClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden1: int = 16, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden1, bias=False)
        self.lin2 = nn.Linear(hidden1, num_classes, bias=False)
        self.dropout = float(dropout)
        # Official glorot initialization uses the same uniform range as Xavier.
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.xavier_uniform_(self.lin2.weight)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # GraphConvolution: dropout -> weight -> support propagation; bias=False.
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = torch.sparse.mm(adj, self.lin1(x))
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = torch.sparse.mm(adj, self.lin2(x))
        return x


class GATHead(nn.Module):
    def __init__(self, in_dim: int, out_channels: int, feature_dropout: float, attention_dropout: float):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_channels, bias=False)
        self.attn_src = nn.Linear(out_channels, 1, bias=True)
        self.attn_dst = nn.Linear(out_channels, 1, bias=True)
        self.out_bias = nn.Parameter(torch.zeros(out_channels))
        self.feature_dropout = float(feature_dropout)
        self.attention_dropout = float(attention_dropout)
        for layer in (self.proj, self.attn_src, self.attn_dst):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                layer.bias.data.fill_(0.0)

    def forward(self, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
        # utils/layers.py::attn_head (dense reference): first input dropout before
        # seq_fts, second dropout on seq_fts after coefficient computation.
        x = F.dropout(x, p=self.feature_dropout, training=self.training)
        seq_fts = self.proj(x)
        score = self.attn_src(seq_fts).squeeze(-1)[src] + self.attn_dst(seq_fts).squeeze(-1)[dst]
        score = F.leaky_relu(score, negative_slope=0.2)
        # Rows are query/source nodes; the graph includes a self-loop for every
        # node, so each denominator is positive. A global constant shift keeps
        # exp bounded while leaving each row-wise softmax unchanged.
        shifted = torch.exp(score - score.max().detach())
        denom = torch.zeros(n_nodes, dtype=x.dtype, device=x.device)
        denom.index_add_(0, src, shifted)
        coefficients = shifted / denom[src].clamp_min(1e-12)
        coefficients = F.dropout(coefficients, p=self.attention_dropout, training=self.training)
        seq_fts = F.dropout(seq_fts, p=self.feature_dropout, training=self.training)
        messages = coefficients.unsqueeze(-1) * seq_fts[dst]
        out = torch.zeros(n_nodes, seq_fts.shape[-1], dtype=x.dtype, device=x.device)
        out.index_add_(0, src, messages)
        return out + self.out_bias


class GATLayer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_channels: int,
        num_heads: int,
        concat: bool,
        activation: str | None,
        feature_dropout: float,
        attention_dropout: float,
    ):
        super().__init__()
        self.heads = nn.ModuleList([
            GATHead(in_dim, out_channels, feature_dropout, attention_dropout)
            for _ in range(num_heads)
        ])
        self.concat = bool(concat)
        self.activation = activation

    def forward(self, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
        outs = [head(x, src, dst, n_nodes) for head in self.heads]
        out = torch.cat(outs, dim=-1) if self.concat else torch.stack(outs, dim=0).mean(dim=0)
        if self.activation == "elu":
            out = F.elu(out)
        elif self.activation is None:
            pass
        else:
            raise ValueError("unsupported GAT activation")
        return out


class GATClassifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        per_head_hidden: int = 8,
        first_heads: int = 8,
        output_heads: int = 1,
        num_classes: int = 2,
        feature_dropout: float = 0.6,
        attention_dropout: float = 0.6,
    ):
        super().__init__()
        self.hidden = GATLayer(
            in_dim,
            per_head_hidden,
            first_heads,
            concat=True,
            activation="elu",
            feature_dropout=feature_dropout,
            attention_dropout=attention_dropout,
        )
        self.output = GATLayer(
            per_head_hidden * first_heads,
            num_classes,
            output_heads,
            concat=False,
            activation=None,
            feature_dropout=feature_dropout,
            attention_dropout=attention_dropout,
        )

    def forward(self, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
        hidden = self.hidden(x, src, dst, n_nodes)
        return self.output(hidden, src, dst, n_nodes)


def _resolve_epochs_patience(method: str, max_epochs: int | None, patience: int | None) -> tuple[int, int]:
    cfg = GCN_CONFIG if method == "gcn" else GAT_CONFIG
    epochs_key = "num_epochs"
    n_epochs = int(cfg[epochs_key] if max_epochs is None else max_epochs)
    pat = int(cfg["patience"] if patience is None else patience)
    if n_epochs <= 0 or pat < 0:
        raise ValueError("max_epochs must be positive and patience nonnegative")
    return n_epochs, pat


def train_gcn_gat(
    ctx: E8Context,
    run_dir: Path,
    method: str,
    seed: int,
    device_name: str = "auto",
    max_epochs: int | None = None,
    patience: int | None = None,
) -> dict[str, Any]:
    assert method in ("gcn", "gat")
    t0 = time.time()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device_name)
    n_epochs, pat = _resolve_epochs_patience(method, max_epochs, patience)
    base_cfg = GCN_CONFIG if method == "gcn" else GAT_CONFIG
    config = dict(base_cfg)
    config.update({
        "num_epochs": n_epochs,
        "patience": pat,
        "device": str(device),
        "seed": int(seed),
        "loss": "two-class cross entropy on review train_mask only",
        "implementation": "faithful PyTorch reimplementation of the official TensorFlow architecture",
    })

    row_l1_normalize_inplace(ctx.x)
    x = torch.from_numpy(ctx.x).to(device)
    n_nodes = ctx.node_count
    u, v = ctx.p2r_unified()
    edge_u = np.concatenate([u, v])
    edge_v = np.concatenate([v, u])

    if method == "gcn":
        adj = make_normalized_adjacency(n_nodes, edge_u, edge_v, self_loop_weight=1.0)
        adj_t = scipy_coo_to_torch(adj.tocoo(), device)
        del adj
        model = GCNClassifier(
            FEATURE_DIM,
            hidden1=int(GCN_CONFIG["hidden1"]),
            num_classes=2,
            dropout=float(GCN_CONFIG["dropout"]),
        ).to(device)
        optimizer = torch.optim.Adam([
            {"params": [model.lin1.weight], "weight_decay": float(GCN_CONFIG["weight_decay"])},
            {"params": [model.lin2.weight], "weight_decay": 0.0},
        ], lr=float(GCN_CONFIG["learning_rate"]))

        def forward_all() -> torch.Tensor:
            return model(x, adj_t)

    else:
        # GAT uses a masked attention mask, not GCN's degree-normalized matrix.
        # Keep both directions and add every self-loop exactly once.
        all_i = np.concatenate([edge_u, edge_v, np.arange(n_nodes, dtype=np.int64)])
        all_j = np.concatenate([edge_v, edge_u, np.arange(n_nodes, dtype=np.int64)])
        keys = np.unique(all_i.astype(np.int64) * np.int64(n_nodes) + all_j.astype(np.int64))
        src_np = (keys // np.int64(n_nodes)).astype(np.int64)
        dst_np = (keys % np.int64(n_nodes)).astype(np.int64)
        src_t = torch.from_numpy(src_np).to(device)
        dst_t = torch.from_numpy(dst_np).to(device)
        del edge_u, edge_v, all_i, all_j, keys
        model = GATClassifier(
            FEATURE_DIM,
            per_head_hidden=int(GAT_CONFIG["hidden_units_per_head"][0]),
            first_heads=int(GAT_CONFIG["num_heads"][0]),
            output_heads=int(GAT_CONFIG["num_heads"][1]),
            num_classes=2,
            feature_dropout=float(GAT_CONFIG["feature_dropout"]),
            attention_dropout=float(GAT_CONFIG["attention_dropout"]),
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(GAT_CONFIG["learning_rate"]),
            weight_decay=float(GAT_CONFIG["l2_coef"]),
        )

        def forward_all() -> torch.Tensor:
            return model(x, src_t, dst_t, n_nodes)

    n_papers = ctx.paper_count
    y_all_reviews = torch.from_numpy(ctx.review_labels.astype(np.int64)).to(device)
    train_local = np.flatnonzero(ctx.review_masks["train_mask"])
    val_local = np.flatnonzero(ctx.review_masks["val_mask"])
    test_local = np.flatnonzero(ctx.review_masks["test_mask"])
    train_idx_t = torch.from_numpy(train_local.astype(np.int64)).to(device)
    val_idx_t = torch.from_numpy(val_local.astype(np.int64)).to(device)
    test_idx_t = torch.from_numpy(test_local.astype(np.int64)).to(device)
    y_train_t = y_all_reviews[train_idx_t]

    state_path = run_dir / "state.pt"
    if state_path.exists():
        state = load_torch_state(state_path)
        assert state.get("method") == method and int(state.get("seed", -1)) == int(seed)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        optimizer_to(optimizer, device)
        restore_rng(state["rng"])
        print(method.upper() + "_RESUME", state["epochs_completed"], state.get("best_epoch"), flush=True)
    else:
        state = {
            "schema": 1,
            "method": method,
            "seed": int(seed),
            "epochs_completed": 0,
            "early_stop": False,
            "best_epoch": -1,
            "best_score": float("-inf"),
            "best_val": None,
            "best_val_loss": None,
            "best_model": None,
            "counter": 0,
            "history": [],
            "config": config,
        }

    if not state["early_stop"] and int(state["epochs_completed"]) < n_epochs:
        for epoch in range(int(state["epochs_completed"]), n_epochs):
            t_epoch = time.time()
            model.train()
            optimizer.zero_grad()
            logits = forward_all()
            train_logits = logits[n_papers:][train_idx_t]
            loss = F.cross_entropy(train_logits, y_train_t)
            train_value = float(loss.detach().cpu().item())
            if not np.isfinite(train_value):
                raise FloatingPointError(method + " training loss became non-finite")
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_logits_t = forward_all()[n_papers:][val_idx_t]
                val_loss = float(F.cross_entropy(val_logits_t, y_all_reviews[val_idx_t]).detach().cpu().item())
                val_logits_np = val_logits_t.detach().cpu().numpy()
            val_metrics, _ = metrics_from_logits(ctx.review_labels[val_local], val_logits_np)
            val_score = selection_score(val_metrics)
            improved = val_score > float(state["best_score"])
            if improved:
                state["best_score"] = float(val_score)
                state["best_epoch"] = int(epoch)
                state["best_val"] = val_metrics
                state["best_val_loss"] = val_loss
                state["best_model"] = to_cpu(model.state_dict())
                state["counter"] = 0
            else:
                state["counter"] = int(state["counter"]) + 1
            state["epochs_completed"] = int(epoch + 1)
            state["history"].append({
                "epoch": int(epoch),
                "train_loss": train_value,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_micro_f1": val_metrics["micro_f1"],
                "val_auroc": val_metrics["auroc"],
                "val_loss": val_loss,
                "val_selection": val_score,
                "improved": bool(improved),
                "counter": int(state["counter"]),
                "epoch_seconds": round(time.time() - t_epoch, 3),
            })
            if (not improved) and int(state["counter"]) >= pat:
                state["early_stop"] = True
            state["model"] = to_cpu(model.state_dict())
            state["optimizer"] = to_cpu(optimizer.state_dict())
            state["rng"] = capture_rng()
            atomic_torch_save(state, state_path)
            print(
                method.upper() + "_EPOCH", epoch,
                "train_loss %.6f" % train_value,
                "val_loss %.6f" % val_loss,
                "val_macro %.4f" % val_metrics["macro_f1"],
                "val_acc %.4f" % val_metrics["accuracy"],
                "score %.4f" % val_score,
                "best", bool(improved), "best_epoch", state["best_epoch"],
                "counter", state["counter"], "elapsed %.1f" % (time.time() - t0),
                flush=True,
            )
            if state["early_stop"]:
                print(method.upper() + "_EARLY_STOP", epoch, flush=True)
                break

    if state.get("best_model") is None:
        raise RuntimeError(method + " completed no optimizer step; no trained checkpoint exists")
    model.load_state_dict(state["best_model"])
    model.eval()
    with torch.no_grad():
        test_logits_t = forward_all()[n_papers:][test_idx_t]
        test_logits = test_logits_t.detach().cpu().numpy()
    test_labels = ctx.review_labels[test_local]
    test_metrics, test_prob = metrics_from_logits(test_labels, test_logits)
    save_test_predictions(run_dir, ctx, test_local, test_logits, test_prob, test_labels)
    atomic_torch_save(
        {"method": method, "seed": int(seed), "best_epoch": int(state["best_epoch"]),
         "config": config, "state_dict": state["best_model"]},
        run_dir / "best_model.pt",
    )
    write_history_csv(
        run_dir / "history.csv",
        state["history"],
        ["epoch", "train_loss", "val_accuracy", "val_macro_f1", "val_micro_f1", "val_auroc",
         "val_loss", "val_selection", "improved", "counter", "epoch_seconds"],
    )
    result = {
        "method": method,
        "context": ctx.meta["context"],
        "protocol": ctx.meta["protocol"],
        "seed": int(seed),
        "implementation": "faithful PyTorch reimplementation of the official architecture; see config for adaptations",
        "source": SOURCE_REVISIONS[method],
        "config": config,
        "epochs_completed": int(state["epochs_completed"]),
        "early_stop": bool(state["early_stop"]),
        "best_epoch": int(state["best_epoch"]),
        "best_score": float(state["best_score"]),
        "best_val": state["best_val"],
        "best_val_loss": float(state["best_val_loss"]),
        "test": test_metrics,
        "test_n": int(len(test_labels)),
        "test_pos": int(test_labels.sum()),
        "graph_sha256": ctx.graph_sha256,
        "graph_meta_sha256": ctx.meta_sha256,
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    atomic_write_json(run_dir / "result.json", result)
    return result
