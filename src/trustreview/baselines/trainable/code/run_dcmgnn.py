#!/usr/bin/env python3
"""E10 priority runner for task-adapted DCMGNN on E8-B, seeds 0-4.

Use a modern environment with Python >= 3.9 and torch >= 1.13.  This runner
does not need DGL: first export the E8 graph with export_e10_graph_npz.py.
It imports the official DCMGNN class and keeps both its explicit and implicit
channels plus its four-channel fusion.  The recommendation-only BPR and
relation/chain contrastive losses are replaced by review binary cross-entropy.
"""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e10_common import (
    DEFAULT_META, SEEDS, atomic_torch_save, binary_metrics, capture_rng,
    finalize_run, read_json, restore_rng, save_test_predictions,
    scalar_logit_to_two, seed_everything, selection_score, sha256_file,
    target_uids, to_cpu, torch_load, validate_context,
)


def make_model_class(official_dcmgnn):
    class E10DCMGNN(official_dcmgnn):
        """Official dual-channel graph stack with E8 text inputs and a task head."""

        def __init__(
            self, num_users, num_items, review_features, paper_features,
            embedding_dim, num_layers, fusion_mode="static", dropout=0.0,
        ):
            super(E10DCMGNN, self).__init__(
                num_users=int(num_users), num_items=int(num_items),
                behaviors=("association",), target_behavior="association",
                relation_order=("association",), num_bbps=1,
                embedding_dim=int(embedding_dim), num_layers=int(num_layers),
                behavior_layers=(int(num_layers),), fusion_mode=fusion_mode,
                prior_behavior=None, prior_alpha=1.0, dropout=float(dropout),
            )
            text_dim = int(review_features.shape[1])
            if int(paper_features.shape[1]) != text_dim:
                raise ValueError("review/paper text dimensions differ")
            self.text_user = nn.Linear(text_dim, int(embedding_dim))
            self.text_item = nn.Linear(text_dim, int(embedding_dim))
            self.classifier = nn.Linear(int(embedding_dim), 1)
            for layer in (self.text_user, self.text_item, self.classifier):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
            self.register_buffer(
                "_e10_review_text", review_features.float().contiguous(), persistent=False
            )
            self.register_buffer(
                "_e10_paper_text", paper_features.float().contiguous(), persistent=False
            )

        def all_embeddings(self):
            # Original learnable IDs remain.  The text-projected term gives every
            # validation/test review a representation without looking at labels.
            users = self.user_embedding.weight + self.text_user(self._e10_review_text)
            items = self.item_embedding.weight + self.text_item(self._e10_paper_text)
            return torch.cat((users, items), dim=0)

    return E10DCMGNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-root", required=True)
    parser.add_argument("--graph-cache", required=True,
                        help="NPZ produced by export_e10_graph_npz.py in the E4/DGL environment")
    parser.add_argument("--meta", default=str(DEFAULT_META))
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=0,
                        help="0 keeps the official 200-epoch budget; positive enables early stopping")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--fusion-mode", default="static", choices=["static", "dynamic"])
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
    import sys
    sys.path.insert(0, str(official_root))
    from dcmgnn import data as official_data
    from dcmgnn.model import DCMGNN as OfficialDCMGNN

    E10DCMGNN = make_model_class(OfficialDCMGNN)
    meta = read_json(args.meta)
    context, protocol = validate_context(meta)
    with np.load(args.graph_cache, allow_pickle=False) as cache:
        review_feat = np.array(cache["review_feat"], dtype=np.float32, copy=True)
        paper_feat = np.array(cache["paper_feat"], dtype=np.float32, copy=True)
        paper_idx = np.array(cache["paper_idx"], dtype=np.int64, copy=True)
        review_idx = np.array(cache["review_idx"], dtype=np.int64, copy=True)
        labels = np.array(cache["labels"], dtype=np.int64, copy=True)
        train_mask = np.array(cache["train_mask"], dtype=bool, copy=True)
        val_mask = np.array(cache["val_mask"], dtype=bool, copy=True)
        test_mask = np.array(cache["test_mask"], dtype=bool, copy=True)
    n_review, text_dim = review_feat.shape
    n_paper = int(paper_feat.shape[0])
    if text_dim != 5000 or paper_feat.shape[1] != 5000:
        raise ValueError("E10 graph cache must contain only the shared 5000-dim text attributes")
    if n_review != int(meta["n_reviews"]) or n_paper != int(meta["n_papers"]):
        raise ValueError("graph cache node counts do not match E8-B meta")
    if len(labels) != n_review or not np.allclose(
        [train_mask.sum(), val_mask.sum(), test_mask.sum()],
        [meta["masks"]["train"], meta["masks"]["val"], meta["masks"]["test"]],
    ):
        raise ValueError("graph cache masks do not match E8-B meta")
    if not np.isfinite(review_feat).all() or not np.isfinite(paper_feat).all():
        raise ValueError("non-finite node attributes")

    # Keep real E8 associations once.  has/about are two storage directions of
    # the same paper-review association, and official _build_norm_adj adds both
    # directions itself from an undirected (user,item) pair.
    edges = set((int(r), int(p)) for p, r in zip(paper_idx.tolist(), review_idx.tolist()))
    if len(edges) != len(paper_idx):
        raise ValueError("duplicate paper-review pairs in graph cache")
    norm_adj = official_data._build_norm_adj(edges, n_review, n_paper)
    pattern_features = official_data._build_pattern_features([edges], n_review, n_paper)
    view = SimpleNamespace(
        config=SimpleNamespace(
            name="e8_fixed_B_single_association",
            behaviors=("association",), target_behavior="association",
            relation_order=("association",),
        ),
        num_users=int(n_review), num_items=int(n_paper),
        train_edges={"association": edges}, test_edges={"association": set()},
        relation_adjs={"association": norm_adj},
        bbp_adjs=[norm_adj], bbp_names=[("association",)],
        pattern_features=pattern_features,
    )
    # The official forward only reads relation_adjs, bbp_adjs, pattern_features.
    view.relation_adjs = {"association": norm_adj.to(device)}
    view.bbp_adjs = [norm_adj.to(device)]
    view.pattern_features = pattern_features.to(device)
    train_ids_np = np.flatnonzero(train_mask).astype(np.int64)
    val_ids_np = np.flatnonzero(val_mask).astype(np.int64)
    test_ids_np = np.flatnonzero(test_mask).astype(np.int64)
    train_ids = torch.from_numpy(train_ids_np).long().to(device)
    val_ids = torch.from_numpy(val_ids_np).long().to(device)
    test_ids = torch.from_numpy(test_ids_np).long().to(device)
    y_train = torch.from_numpy(labels[train_mask]).float().to(device)
    val_y = labels[val_mask].astype(np.int64)
    test_y = labels[test_mask].astype(np.int64)

    run_config = {
        "method": "dcmgnn", "method_label": "DCMGNN（task-adapted）",
        "context": context, "protocol": protocol, "seed": int(args.seed),
        "epochs": int(args.epochs), "patience": int(args.patience), "lr": float(args.lr),
        "weight_decay": float(args.weight_decay), "optimizer": "Adam",
        "embedding_dim": int(args.embedding_dim), "num_layers": int(args.num_layers),
        "behavior_layers": [int(args.num_layers)], "dropout": float(args.dropout),
        "fusion_mode": args.fusion_mode, "selection": "(macro_f1 + micro_f1) / 2",
        "loss": "BCEWithLogitsLoss on training reviews",
        "behaviors": ["association"], "target_behavior": "association",
        "text_input": "official ID embedding + trainable 5000 -> embedding_dim projection",
        "text_dim_used": 5000, "five_consistency_columns": False,
        "removed_recommendation_losses": ["BPR", "relation_contrastive", "chain_contrastive"],
        "explicit_l2_regularizer": False,
        "official_root": str(official_root), "graph_cache": str(Path(args.graph_cache).resolve()),
        "graph_cache_sha256": sha256_file(args.graph_cache),
        "graph_sha256": meta.get("graph_sha256"),
        "graph_meta_sha256": sha256_file(args.meta),
    }
    state_path = run_dir / "state.pt"

    seed_everything(int(args.seed))
    review_features_cpu = torch.from_numpy(review_feat)
    paper_features_cpu = torch.from_numpy(paper_feat)
    model = E10DCMGNN(
        num_users=n_review, num_items=n_paper,
        review_features=review_features_cpu, paper_features=paper_features_cpu,
        embedding_dim=args.embedding_dim, num_layers=args.num_layers,
        fusion_mode=args.fusion_mode, dropout=args.dropout,
    ).to(device)
    del review_features_cpu, paper_features_cpu
    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    state = None
    if state_path.exists():
        state = torch_load(state_path)
        if state.get("config") != run_config:
            raise ValueError("existing state config differs from this invocation")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        state["resume_count"] = int(state.get("resume_count", 0)) + 1
        print("RESUMED", state["epochs_completed"], "best", state["best_epoch"], flush=True)
    else:
        state = {
            "schema": 1, "config": run_config, "epochs_completed": 0,
            "early_stop": False, "best_epoch": -1, "best_score": float("-inf"),
            "best_val": None, "best_model": None, "counter": 0,
            "history": [], "elapsed_seconds": 0.0, "resume_count": 0,
        }

    def evaluate(indices):
        model.eval()
        with torch.no_grad():
            outputs = model(view)
            review_embed = outputs["final"][:n_review]
            logits = model.classifier(review_embed[indices]).squeeze(1)
            return logits.detach().cpu().numpy()

    history = list(state["history"])
    completed = int(state["epochs_completed"])
    for epoch in range(completed + 1, int(args.epochs) + 1):
        if state.get("early_stop", False):
            break
        t_epoch = time.time()
        model.train()
        optimizer.zero_grad()
        outputs = model(view)
        review_embed = outputs["final"][:n_review]
        logits = model.classifier(review_embed[train_ids]).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, y_train)
        loss.backward()
        optimizer.step()

        val_logits = evaluate(val_ids)
        val = binary_metrics(val_y, val_logits)
        val_score = selection_score(val)
        improved = val_score > float(state["best_score"])
        if improved:
            state["best_score"] = float(val_score)
            state["best_epoch"] = int(epoch)
            state["best_val"] = val
            state["best_model"] = to_cpu(model.state_dict())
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
            "val_accuracy": val["accuracy"], "val_auroc": val["auroc"],
            "val_macro_f1": val["macro_f1"], "val_micro_f1": val["micro_f1"],
            "val_selection": val_score, "improved": bool(improved),
            "counter": int(state["counter"]), "epoch_seconds": round(epoch_seconds, 3),
        })
        state["history"] = history
        state["model"] = to_cpu(model.state_dict())
        state["optimizer"] = to_cpu(optimizer.state_dict())
        state["rng"] = capture_rng()
        state["wall_seconds"] = round(time.time() - t_wall, 3)
        atomic_torch_save(state, state_path)
        print(
            "EPOCH", epoch, "loss %.6f" % float(loss.detach().cpu().item()),
            "val_auroc %.4f val_macro %.4f val_micro %.4f" %
            (val["auroc"], val["macro_f1"], val["micro_f1"]),
            "best", improved, "best_epoch", state["best_epoch"], "counter", state["counter"],
            "elapsed %.1f" % (time.time() - t_wall), flush=True,
        )
        if state.get("early_stop", False):
            print("EARLY_STOP", epoch, flush=True)
            break

    if state.get("best_model") is None:
        raise RuntimeError("training finished without a validation checkpoint")
    model.load_state_dict(state["best_model"])
    test_logits_scalar = evaluate(test_ids)
    test_logits = scalar_logit_to_two(test_logits_scalar)
    test = binary_metrics(test_y, test_logits)
    uid = target_uids(meta, test_ids_np)
    save_test_predictions(
        run_dir / "test_predictions.npz", test_ids_np, uid, test_y, test_logits
    )
    result = {
        "method": "dcmgnn", "method_label": run_config["method_label"],
        "implementation_type": "official DCMGNN model with E10 single-relation/text/binary-head adapter",
        "context": context, "protocol": protocol, "seed": int(args.seed),
        "epochs_completed": int(state["epochs_completed"]),
        "early_stop": bool(state["early_stop"]),
        "best_epoch": int(state["best_epoch"]), "best_score": float(state["best_score"]),
        "best_val": state["best_val"], "test": test,
        "test_n": int(len(test_y)), "test_pos": int(test_y.sum()),
        "elapsed_seconds": float(state["elapsed_seconds"]),
        "wall_seconds": round(time.time() - t_wall, 3),
        "graph_sha256": meta.get("graph_sha256"),
        "graph_meta_sha256": sha256_file(args.meta),
        "config": run_config, "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    finalize_run(run_dir, result, history)
    print(
        "RESULT", "seed", args.seed, "best_epoch", state["best_epoch"],
        "test_auroc %.4f test_macro %.4f" % (test["auroc"], test["macro_f1"]), flush=True
    )


if __name__ == "__main__":
    main()
