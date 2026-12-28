#!/usr/bin/env python3
"""E10 DMGI adapter: one-view official architecture, frozen H + shared probe."""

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
from e10_four_common import optimizer_to, resolve_device, restore_rng, row_l1_normalize_inplace
from e10_four_common import save_test_predictions, scipy_coo_to_torch, to_cpu
from e10_four_common import write_history_csv
from e10_probe import fit_unified_probe, save_probe_artifacts


DMGI_CONFIG: dict[str, Any] = {
    "variant": "official DMGI core, single-view degeneration, unfrozen upstream + shared logistic probe",
    "hid_units": 64,
    "lr": 0.0005,
    "l2_coef": 0.0001,
    "drop_prob": 0.5,
    "reg_coef": 0.001,
    "sc": 3.0,
    "nheads": 1,
    "isAttn": True,
    "isSemi": False,
    "isBias": False,
    "activation": "relu",
    "nb_epochs": 10000,
    "patience": 20,
    "batch_size": 1,
    "views": 1,
    "feature_preprocessing": "official row-L1 normalization of the shared 5000 columns",
    "checkpoint_fix": "post-optimizer-step, eval-mode unsupervised loss on a fixed negative permutation",
    "labels_used_by_upstream": False,
}


def _xavier_uniform(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, nn.Linear):
            nn.init.xavier_uniform_(child.weight)
            if child.bias is not None:
                child.bias.data.fill_(0.0)
        elif isinstance(child, nn.Bilinear):
            nn.init.xavier_uniform_(child.weight)
            if child.bias is not None:
                child.bias.data.fill_(0.0)


class DMGIGCN(nn.Module):
    def __init__(self, in_ft: int, out_ft: int, drop_prob: float, activation: str = "relu", use_bias: bool = False):
        super().__init__()
        self.fc = nn.Linear(in_ft, out_ft, bias=False)
        self.use_bias = bool(use_bias)
        if self.use_bias:
            self.bias = nn.Parameter(torch.zeros(out_ft))
        else:
            self.register_parameter("bias", None)
        if activation == "relu":
            self.act = nn.ReLU()
        else:
            raise ValueError("E10 freezes DMGI activation to relu")
        self.drop_prob = float(drop_prob)
        _xavier_uniform(self)

    def forward(self, seq: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        seq = F.dropout(seq, p=self.drop_prob, training=self.training)
        seq = self.fc(seq)
        seq = torch.sparse.mm(adj, seq.squeeze(0)).unsqueeze(0)
        if self.use_bias:
            seq = seq + self.bias
        return self.act(seq)


class AvgReadout(nn.Module):
    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        return torch.mean(seq, dim=1)


class Discriminator(nn.Module):
    def __init__(self, hid_units: int):
        super().__init__()
        self.bilinear = nn.Bilinear(hid_units, hid_units, 1)
        _xavier_uniform(self)

    def forward(
        self,
        summary: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        c_x = summary.unsqueeze(1).expand_as(positive)
        pos_score = self.bilinear(positive, c_x).squeeze(2)
        neg_score = self.bilinear(negative, c_x).squeeze(2)
        return torch.cat((pos_score, neg_score), dim=1)


class ViewAttention(nn.Module):
    """Official DMGI relation attention, generic over views, degenerate at one view."""

    def __init__(self, hid_units: int, n_views: int):
        super().__init__()
        self.A = nn.ModuleList([nn.Linear(hid_units, 1) for _ in range(n_views)])
        for layer in self.A:
            nn.init.xavier_normal_(layer.weight)
            layer.bias.data.fill_(0.0)

    def attn_feature(self, features: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        scores = [self.A[i](feat.squeeze(0)) for i, feat in enumerate(features)]
        weights = F.softmax(torch.cat(scores, dim=1), dim=-1)
        stacked = torch.stack([feat.squeeze(0) for feat in features], dim=0)
        out = (stacked * weights.transpose(0, 1).unsqueeze(-1)).sum(dim=0).unsqueeze(0)
        return out, weights

    def attn_summary(self, summaries: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        scores = [self.A[i](summary.squeeze(0)).reshape(-1) for i, summary in enumerate(summaries)]
        weights = F.softmax(torch.stack(scores, dim=0), dim=0)
        stacked = torch.stack([summary.squeeze(0) for summary in summaries], dim=0)
        out = (stacked * weights.unsqueeze(-1)).sum(dim=0).unsqueeze(0)
        return out, weights

    def forward(
        self,
        pos: list[torch.Tensor],
        neg: list[torch.Tensor],
        summaries: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos_agg, _ = self.attn_feature(pos)
        neg_agg, _ = self.attn_feature(neg)
        summary_agg, _ = self.attn_summary(summaries)
        return pos_agg, neg_agg, summary_agg


class DMGIModel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_nodes: int,
        hid_units: int = 64,
        drop_prob: float = 0.5,
        n_heads: int = 1,
        use_attention: bool = True,
        use_bias: bool = False,
    ):
        super().__init__()
        self.gcns = nn.ModuleList([
            DMGIGCN(in_dim, hid_units, drop_prob, activation="relu", use_bias=use_bias)
        ])
        self.disc = Discriminator(hid_units)
        self.H = nn.Parameter(torch.empty(1, n_nodes, hid_units, dtype=torch.float32))
        nn.init.xavier_normal_(self.H)
        self.readout = AvgReadout()
        self.n_heads = int(n_heads) if use_attention else 0
        self.attentions = nn.ModuleList(
            [ViewAttention(hid_units, n_views=1) for _ in range(self.n_heads)]
        ) if use_attention else None

    def forward(
        self,
        features: list[torch.Tensor],
        adjacencies: list[torch.Tensor],
        corrupted: list[torch.Tensor],
    ) -> dict[str, Any]:
        assert len(features) == len(adjacencies) == len(corrupted) == 1
        h_pos_all: list[torch.Tensor] = []
        h_neg_all: list[torch.Tensor] = []
        summaries: list[torch.Tensor] = []
        logits: list[torch.Tensor] = []
        for i in range(1):
            h_pos = self.gcns[i](features[i], adjacencies[i])
            summary = torch.sigmoid(self.readout(h_pos))
            h_neg = self.gcns[i](corrupted[i], adjacencies[i])
            logits.append(self.disc(summary, h_pos, h_neg))
            h_pos_all.append(h_pos)
            h_neg_all.append(h_neg)
            summaries.append(summary)

        if self.attentions is not None:
            pos_heads: list[torch.Tensor] = []
            neg_heads: list[torch.Tensor] = []
            summary_heads: list[torch.Tensor] = []
            for attention in self.attentions:
                p_one, n_one, s_one = attention(h_pos_all, h_neg_all, summaries)
                pos_heads.append(p_one)
                neg_heads.append(n_one)
                summary_heads.append(s_one)
            h_pos_agg = torch.mean(torch.stack(pos_heads, dim=0), dim=0)
            h_neg_agg = torch.mean(torch.stack(neg_heads, dim=0), dim=0)
        else:
            # Single-view fallback (attention disabled): mean over the one view.
            h_pos_agg = torch.mean(torch.stack(h_pos_all, dim=0), dim=0)
            h_neg_agg = torch.mean(torch.stack(h_neg_all, dim=0), dim=0)
        reg_loss = ((self.H - h_pos_agg) ** 2).sum() - ((self.H - h_neg_agg) ** 2).sum()
        return {"logits": logits, "reg_loss": reg_loss}


def _resolve_epochs_patience(max_epochs: int | None, patience: int | None) -> tuple[int, int]:
    n_epochs = int(DMGI_CONFIG["nb_epochs"] if max_epochs is None else max_epochs)
    pat = int(DMGI_CONFIG["patience"] if patience is None else patience)
    if n_epochs <= 0 or pat < 0:
        raise ValueError("max_epochs must be positive and patience nonnegative")
    return n_epochs, pat


def train_dmgi(
    ctx: E8Context,
    run_dir: Path,
    seed: int,
    device_name: str = "auto",
    max_epochs: int | None = None,
    patience: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device_name)
    n_epochs, pat = _resolve_epochs_patience(max_epochs, patience)
    config = dict(DMGI_CONFIG)
    config.update({"nb_epochs": n_epochs, "patience": pat, "device": str(device)})

    # The only input matrix is the shared graph TF-IDF snapshot; normalization
    # below is the official model-internal preprocessing, not a new feature set.
    row_l1_normalize_inplace(ctx.x)
    x_cpu = torch.from_numpy(ctx.x)
    x = x_cpu.to(device).unsqueeze(0)
    n_nodes = ctx.node_count
    u, v = ctx.p2r_unified()
    edge_u = np.concatenate([u, v])
    edge_v = np.concatenate([v, u])
    adj_cpu = make_normalized_adjacency(n_nodes, edge_u, edge_v, float(DMGI_CONFIG["sc"]))
    adj = scipy_coo_to_torch(adj_cpu.tocoo(), device)
    del adj_cpu, edge_u, edge_v

    model = DMGIModel(
        in_dim=FEATURE_DIM,
        n_nodes=n_nodes,
        hid_units=int(DMGI_CONFIG["hid_units"]),
        drop_prob=float(DMGI_CONFIG["drop_prob"]),
        n_heads=int(DMGI_CONFIG["nheads"]),
        use_attention=bool(DMGI_CONFIG["isAttn"]),
        use_bias=bool(DMGI_CONFIG["isBias"]),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(DMGI_CONFIG["lr"]),
        weight_decay=float(DMGI_CONFIG["l2_coef"]),
    )
    bce = nn.BCEWithLogitsLoss()
    bce_labels = torch.cat((torch.ones(1, n_nodes), torch.zeros(1, n_nodes)), dim=1).to(device)
    eval_generator = torch.Generator(device="cpu")
    eval_generator.manual_seed(int(seed) + 104729)
    eval_perm = torch.randperm(n_nodes, generator=eval_generator).to(device)

    def unsupervised_loss(perm: torch.Tensor):
        summary = model([x], [adj], [x[:, perm, :]])
        loss = None
        for logit in summary["logits"]:
            part = bce(logit, bce_labels)
            loss = part if loss is None else loss + part
        assert loss is not None
        return loss + float(DMGI_CONFIG["reg_coef"]) * summary["reg_loss"]

    state_path = run_dir / "state.pt"
    start_epoch = 0
    if state_path.exists():
        state = load_torch_state(state_path)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        optimizer_to(optimizer, device)
        restore_rng(state["rng"])
        start_epoch = int(state["epochs_completed"])
        print("DMGI_RESUME", start_epoch, state.get("best_epoch"), flush=True)
    else:
        state = {
            "schema": 1,
            "method": "dmgi",
            "seed": int(seed),
            "epochs_completed": 0,
            "early_stop": False,
            "best_epoch": -1,
            "best_loss": float("inf"),
            "best_model": None,
            "counter": 0,
            "history": [],
            "config": config,
        }

    if not state["early_stop"] and start_epoch < n_epochs:
        for epoch in range(start_epoch, n_epochs):
            t_epoch = time.time()
            model.train()
            optimizer.zero_grad()
            train_perm = torch.randperm(n_nodes, device=device)
            loss = unsupervised_loss(train_perm)
            train_value = float(loss.detach().cpu().item())
            if not np.isfinite(train_value):
                raise FloatingPointError("DMGI training objective became non-finite")
            loss.backward()
            optimizer.step()

            # The official code compared/saved before backward and optimizer.step.
            # Fixed here: score the updated weights in eval mode on a fixed
            # permutation drawn only from unlabeled structure/features.
            model.eval()
            with torch.no_grad():
                eval_value = float(unsupervised_loss(eval_perm).detach().cpu().item())
            if not np.isfinite(eval_value):
                raise FloatingPointError("DMGI post-step objective became non-finite")
            improved = eval_value < float(state["best_loss"])
            if improved:
                state["best_loss"] = eval_value
                state["best_epoch"] = int(epoch)
                state["best_model"] = to_cpu(model.state_dict())
                state["counter"] = 0
            else:
                state["counter"] = int(state["counter"]) + 1
            state["epochs_completed"] = int(epoch + 1)
            state["history"].append({
                "epoch": int(epoch),
                "train_loss_pre_step": train_value,
                "post_step_unsupervised_loss": eval_value,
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
                "DMGI_EPOCH", epoch,
                "train_loss %.6f" % train_value,
                "post_step_loss %.6f" % eval_value,
                "best", bool(improved), "best_epoch", state["best_epoch"],
                "counter", state["counter"], "elapsed %.1f" % (time.time() - t0),
                flush=True,
            )
            if state["early_stop"]:
                print("DMGI_EARLY_STOP", epoch, flush=True)
                break

    if state.get("best_model") is None:
        raise RuntimeError("DMGI completed no optimizer step; no trained checkpoint exists")
    model.load_state_dict(state["best_model"])
    model.eval()
    with torch.no_grad():
        emb_node = model.H.detach()[0].cpu().numpy().astype(np.float32)
    review_emb = emb_node[ctx.paper_count:].astype(np.float64)
    np.save(run_dir / "review_embeddings.npy", review_emb.astype(np.float32))
    atomic_torch_save(
        {"method": "dmgi", "seed": int(seed), "best_epoch": int(state["best_epoch"]),
         "config": config, "state_dict": state["best_model"]},
        run_dir / "best_model.pt",
    )
    write_history_csv(
        run_dir / "history.csv",
        state["history"],
        ["epoch", "train_loss_pre_step", "post_step_unsupervised_loss", "improved", "counter", "epoch_seconds"],
    )

    train_idx = np.flatnonzero(ctx.review_masks["train_mask"])
    val_idx = np.flatnonzero(ctx.review_masks["val_mask"])
    test_idx = np.flatnonzero(ctx.review_masks["test_mask"])
    probe = fit_unified_probe(review_emb, ctx.review_labels, train_idx, val_idx, test_idx, seed)
    save_probe_artifacts(run_dir, probe)
    save_test_predictions(run_dir, ctx, test_idx, probe["test_logits"], probe["test_prob"], probe["test_label"])
    result = {
        "method": "dmgi",
        "context": ctx.meta["context"],
        "protocol": ctx.meta["protocol"],
        "seed": int(seed),
        "implementation": "E10 faithful reimplementation of the official DMGI core, with documented single-view and checkpoint adaptations",
        "source": SOURCE_REVISIONS["dmgi"],
        "config": config,
        "epochs_completed": int(state["epochs_completed"]),
        "early_stop": bool(state["early_stop"]),
        "best_epoch": int(state["best_epoch"]),
        "best_unsupervised_loss": float(state["best_loss"]),
        "probe": {
            "selected_C": float(probe["selected_C"]),
            "candidates": probe["candidates"],
            "classification_rule": probe["classification_rule"],
            "feature_scaling": "training-review standardization, fitted before C selection",
        },
        "val": probe["val"],
        "test": probe["test"],
        "test_n": int(len(probe["test_label"])),
        "test_pos": int(probe["test_label"].sum()),
        "graph_sha256": ctx.graph_sha256,
        "graph_meta_sha256": ctx.meta_sha256,
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    atomic_write_json(run_dir / "result.json", result)
    return result
