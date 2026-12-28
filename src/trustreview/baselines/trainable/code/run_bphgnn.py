#!/usr/bin/env python3
"""E10 priority runner for task-adapted BPHGNN on E8-B, seeds 0-4.

The old E4 environment (Python 3.8, torch 1.10, DGL 0.7.2) is sufficient.
The official GraphConvolution/LogReg layers and MHGCN.forward are used after
loading the locked official source tree.  This adapter changes only the
single-relation adjacency plumbing and replaces the leaky official evaluator.
"""

import argparse
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e10_common import (
    DEFAULT_GRAPH, DEFAULT_META, SEEDS, atomic_torch_save, binary_metrics,
    capture_rng, finalize_run, read_json, restore_rng, save_test_predictions,
    scalar_logit_to_two, seed_everything, selection_score, sha256_file,
    target_uids, to_cpu, torch_load, validate_context, write_history_csv, write_json_atomic,
)


try:
    from info_nce import InfoNCE
    INFO_NCE_BACKEND = "installed_info_nce"
except ImportError:
    INFO_NCE_BACKEND = "e10_row_aligned_dot_fallback"

    class InfoNCE(nn.Module):
        """Numerically standard row-aligned InfoNCE used if the optional package is absent."""

        def __init__(self, temperature=0.1, reduction="mean"):
            super(InfoNCE, self).__init__()
            self.temperature = temperature
            self.reduction = reduction

        def forward(self, query, positive_key):
            logits = torch.matmul(query, positive_key.t()) / self.temperature
            labels = torch.arange(logits.size(0), device=logits.device)
            return F.cross_entropy(logits, labels, reduction=self.reduction)


def single_relation_weight_merge(adjacency, adj_weight):
    """Exact single-channel case of the official multiplex aggregation."""
    if not torch.is_tensor(adjacency) or not adjacency.is_sparse:
        raise TypeError("E10 BPHGNN expects one sparse directed association matrix")
    symmetric = (adjacency + adjacency.transpose(0, 1)).coalesce()
    # PyTorch 1.10 cannot backprop spmm through a sparse matrix that
    # requires grad. Scaling the dense adjacency is the same expression and
    # preserves the gradient of the official learnable adjacency weight.
    return symmetric.to_dense() * adj_weight.reshape(-1)[0]


def silent_forward(model, features, adjacency, encode):
    # The official forward prints struct_weight on every call.
    with contextlib.redirect_stdout(io.StringIO()):
        return model(features, adjacency, encode)


def make_model_class(official_model):
    class SingleRelationBPHGNN(official_model.MHGCN):
        def __init__(self, nfeat, nhid, out_dim, dropout):
            super(SingleRelationBPHGNN, self).__init__(
                nfeat=nfeat, nhid=nhid, out=out_dim, dropout=dropout
            )
            self.weight_b = nn.Parameter(torch.empty(1, 1))
            self.struct_weight = nn.Parameter(torch.empty(1))
            nn.init.uniform_(self.weight_b, a=0.0, b=0.1)
            nn.init.uniform_(self.struct_weight, a=0.0, b=0.1)

    return SingleRelationBPHGNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-root", required=True)
    parser.add_argument("--graph", default=str(DEFAULT_GRAPH))
    parser.add_argument("--meta", default=str(DEFAULT_META))
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--out-dim", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=384, help="Official default; unused by MHGCN")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr-backbone", type=float, default=0.01)
    parser.add_argument("--lr-head", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--contrastive-weight", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=0,
                        help="0 keeps the official fixed 200-step budget; positive enables early stopping")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "complete.json").exists() and (run_dir / "result.json").exists():
        print("ALREADY_COMPLETE", str(run_dir), flush=True)
        return
    t_wall = time.time()
    torch.set_num_threads(int(args.threads))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    official_root = Path(args.official_root).resolve()
    sys.path.insert(0, str(official_root))
    # Import before seeding: src.logreg sets torch.manual_seed(0) at import time.
    import dgl
    import src.Model as official_model
    from src.logreg import LogReg

    official_model.adj_matrix_weight_merge = single_relation_weight_merge

    def graphconv_forward(self, input, adj):
        input = input.float()
        support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support) if adj.is_sparse else torch.mm(adj, support)
        if self.bias is not None:
            return output + self.bias
        return output

    official_model.GraphConvolution.forward = graphconv_forward
    SingleRelationBPHGNN = make_model_class(official_model)

    meta_path = Path(args.meta)
    meta = read_json(meta_path)
    context, protocol = validate_context(meta)
    graph = dgl.load_graphs(args.graph)[0][0]
    if list(graph.ntypes) != ["paper", "review"]:
        raise ValueError("unexpected node types")
    paper_feat = graph.nodes["paper"].data["feat"][:, :5000].float().contiguous()
    review_feat = graph.nodes["review"].data["feat"][:, :5000].float().contiguous()
    if paper_feat.shape[1] != 5000 or review_feat.shape[1] != 5000:
        raise ValueError("E10 graph attributes must be 5000-dimensional")
    if not bool(torch.isfinite(paper_feat).all()) or not bool(torch.isfinite(review_feat).all()):
        raise ValueError("non-finite node attributes")

    n_paper = int(graph.num_nodes("paper"))
    n_review = int(graph.num_nodes("review"))
    n_node = n_paper + n_review
    features = torch.cat((paper_feat, review_feat), dim=0).to(device)
    paper_idx, review_idx = graph.all_edges(etype=("paper", "has", "review"))
    row = paper_idx.long()
    col = review_idx.long() + n_paper
    indices = torch.stack((row, col), dim=0).to(device)
    values = torch.ones(indices.size(1), dtype=torch.float32, device=device)
    adjacency = torch.sparse_coo_tensor(
        indices, values, (n_node, n_node), device=device
    ).coalesce()
    symmetric = (adjacency + adjacency.transpose(0, 1)).coalesce()
    encode = torch.zeros((n_node, 1), dtype=torch.float32, device=device)
    encode.index_add_(0, symmetric.indices()[0], symmetric.values().reshape(-1, 1))
    if int((encode == 0).sum()) > 0:
        print("WARNING_ZERO_DEGREE_NODES", int((encode == 0).sum()), flush=True)

    train_mask = graph.nodes["review"].data["train_mask"].bool()
    val_mask = graph.nodes["review"].data["val_mask"].bool()
    test_mask = graph.nodes["review"].data["test_mask"].bool()
    labels = graph.nodes["review"].data["label"].long()
    train_idx = (torch.nonzero(train_mask, as_tuple=False).flatten() + n_paper).to(device)
    val_idx = (torch.nonzero(val_mask, as_tuple=False).flatten() + n_paper).to(device)
    test_idx = (torch.nonzero(test_mask, as_tuple=False).flatten() + n_paper).to(device)
    train_y = labels[train_mask].to(device)
    val_y = labels[val_mask].numpy().astype(np.int64)
    test_review_ids = torch.nonzero(test_mask, as_tuple=False).flatten().numpy().astype(np.int64)

    run_config = {
        "method": "bphgnn", "method_label": 'BPHGNN (task-adapted, single paper-review association)',
        "context": context, "protocol": protocol, "seed": int(args.seed),
        "epochs": int(args.epochs), "out_dim": int(args.out_dim), "hidden_unused": int(args.hidden),
        "dropout": float(args.dropout), "lr_backbone": float(args.lr_backbone),
        "lr_head": float(args.lr_head), "weight_decay": float(args.weight_decay),
        "contrastive_weight": float(args.contrastive_weight),
        "temperature": float(args.temperature), "patience": int(args.patience),
        "optimizer": "Adam", "selection": "(macro_f1 + micro_f1) / 2",
        "single_relation_input": "paper->review has adjacency, symmetrized by official merge",
        "encode": "symmetric relation degree, N x 1", "info_nce_backend": INFO_NCE_BACKEND,
        "official_root": str(official_root), "graph": str(Path(args.graph).resolve()),
        "graph_sha256": meta.get("graph_sha256"),
        "graph_meta_sha256": sha256_file(meta_path),
        "text_dim_used": 5000, "five_consistency_columns": False,
    }
    state_path = run_dir / "state.pt"

    # Imported LogReg has already run its module-level seed reset above.
    seed_everything(int(args.seed))
    model = SingleRelationBPHGNN(
        nfeat=5000, nhid=int(args.hidden), out_dim=int(args.out_dim), dropout=float(args.dropout)
    ).to(device)
    head = LogReg(int(args.out_dim), 2).to(device)
    contrast = InfoNCE(temperature=float(args.temperature)).to(device)
    optimizer = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": float(args.lr_backbone)},
            {"params": head.parameters(), "lr": float(args.lr_head)},
        ],
        lr=float(args.lr_head),
        weight_decay=float(args.weight_decay),
    )
    xent = nn.CrossEntropyLoss()

    state = None
    if state_path.exists():
        state = torch_load(state_path)
        if state.get("config") != run_config:
            raise ValueError("existing state config differs from this invocation")
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        state["resume_count"] = int(state.get("resume_count", 0)) + 1
        print("RESUMED", state["epochs_completed"], "best", state["best_epoch"], flush=True)
    else:
        state = {
            "schema": 1, "config": run_config, "epochs_completed": 0,
            "early_stop": False, "best_epoch": -1, "best_score": float("-inf"),
            "best_val": None, "best_model": None, "best_head": None,
            "counter": 0, "history": [], "elapsed_seconds": 0.0, "resume_count": 0,
        }

    def forward_train():
        return silent_forward(model, features, adjacency, encode)

    def evaluate(indices):
        model.eval()
        head.eval()
        with torch.no_grad():
            embeds, _, _ = silent_forward(model, features, adjacency, encode)
            return head(embeds[indices]).detach().cpu().numpy()

    history = list(state["history"])
    completed = int(state["epochs_completed"])
    for epoch in range(completed + 1, int(args.epochs) + 1):
        if state.get("early_stop", False):
            break
        t_epoch = time.time()
        model.train()
        head.train()
        optimizer.zero_grad()
        embeds, near_embeds, far_embeds = forward_train()
        logits = head(embeds[train_idx])
        ce_loss = xent(logits, train_y)
        contrast_loss = contrast(near_embeds, far_embeds)
        loss = ce_loss + float(args.contrastive_weight) * contrast_loss
        loss.backward()
        optimizer.step()

        val_logits = evaluate(val_idx)
        val = binary_metrics(val_y, val_logits)
        val_score = selection_score(val)
        improved = val_score > float(state["best_score"])
        if improved:
            state["best_score"] = float(val_score)
            state["best_epoch"] = int(epoch)
            state["best_val"] = val
            state["best_model"] = to_cpu(model.state_dict())
            state["best_head"] = to_cpu(head.state_dict())
            state["counter"] = 0
        else:
            state["counter"] = int(state.get("counter", 0)) + 1
        state["epochs_completed"] = int(epoch)
        if int(args.patience) > 0 and state["counter"] >= int(args.patience):
            state["early_stop"] = True
        epoch_seconds = time.time() - t_epoch
        state["elapsed_seconds"] = float(state.get("elapsed_seconds", 0.0)) + epoch_seconds
        history.append({
            "epoch": int(epoch), "train_loss": float(loss.detach().cpu().item()),
            "train_ce": float(ce_loss.detach().cpu().item()),
            "train_contrast": float(contrast_loss.detach().cpu().item()),
            "val_accuracy": val["accuracy"], "val_auroc": val["auroc"],
            "val_macro_f1": val["macro_f1"], "val_micro_f1": val["micro_f1"],
            "val_selection": val_score, "improved": bool(improved),
            "counter": int(state["counter"]), "epoch_seconds": round(epoch_seconds, 3),
        })
        state["history"] = history
        state["model"] = to_cpu(model.state_dict())
        state["head"] = to_cpu(head.state_dict())
        state["optimizer"] = to_cpu(optimizer.state_dict())
        state["rng"] = capture_rng()
        state["wall_seconds"] = round(time.time() - t_wall, 3)
        atomic_torch_save(state, state_path)
        print(
            "EPOCH", epoch, "loss %.6f" % float(loss.detach().cpu().item()),
            "val_auroc %.4f val_macro %.4f val_micro %.4f" %
            (val["auroc"], val["macro_f1"], val["micro_f1"]),
            "best", improved, "best_epoch", state["best_epoch"],
            "counter", state["counter"], "elapsed %.1f" % (time.time() - t_wall),
            flush=True,
        )
        if state.get("early_stop", False):
            print("EARLY_STOP", epoch, flush=True)
            break

    if state.get("best_model") is None:
        raise RuntimeError("training finished without a validation checkpoint")
    model.load_state_dict(state["best_model"])
    head.load_state_dict(state["best_head"])
    test_logits = evaluate(test_idx)
    test_y = labels[test_mask].numpy().astype(np.int64)
    test = binary_metrics(test_y, test_logits)
    uid = target_uids(meta, test_review_ids)
    save_test_predictions(run_dir / "test_predictions.npz", test_review_ids, uid, test_y, test_logits)

    result = {
        "method": "bphgnn", "method_label": run_config["method_label"],
        "implementation_type": "official BPHGNN model layers and objective with E10 single-relation adapter",
        "context": context, "protocol": protocol, "seed": int(args.seed),
        "epochs_completed": int(state["epochs_completed"]),
        "early_stop": bool(state["early_stop"]),
        "best_epoch": int(state["best_epoch"]), "best_score": float(state["best_score"]),
        "best_val": state["best_val"], "test": test,
        "test_n": int(len(test_y)), "test_pos": int(test_y.sum()),
        "elapsed_seconds": float(state["elapsed_seconds"]),
        "wall_seconds": round(time.time() - t_wall, 3), "smoke": False,
        "graph_sha256": meta.get("graph_sha256"),
        "graph_meta_sha256": sha256_file(meta_path),
        "config": run_config, "info_nce_backend": INFO_NCE_BACKEND,
        "torch_version": torch.__version__, "numpy_version": np.__version__,
    }
    write_history_csv(run_dir / "history.csv", history)
    write_json_atomic(run_dir / "result.json", result)
    finalize_run(run_dir, result, history)
    print(
        "RESULT", "seed", args.seed, "best_epoch", state["best_epoch"],
        "test_auroc %.4f test_macro %.4f" % (test["auroc"], test["macro_f1"]), flush=True
    )


if __name__ == "__main__":
    main()
