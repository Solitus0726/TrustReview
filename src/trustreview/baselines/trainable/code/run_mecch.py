#!/usr/bin/env python3
"""E10 priority runner for the independent official MECCH baseline (E8-B).

Use the existing old E4 environment (Python 3.8, torch 1.10, DGL 0.7.2).
The official model and metapath generator are imported from --official-root.
The subclass below only replaces ``dict | dict`` with a Python-3.8-compatible
merge in the original forward, without changing any layer or operation.
"""

import argparse
import sys
import time
from pathlib import Path

import dgl
import numpy as np
import torch
import torch.nn.functional as F

from e10_common import (
    DEFAULT_GRAPH, DEFAULT_META, SEEDS, atomic_torch_save, binary_metrics,
    capture_rng, finalize_run, read_json, restore_rng, save_test_predictions,
    seed_everything, selection_score, sha256_file, target_uids, to_cpu,
    torch_load, validate_context,
)


def make_model_class(official_mecch):
    class E10MECCH(official_mecch):
        def forward(self, blocks, x_dict):
            # Exact official MECCH.forward, with Python 3.8 dict merging.
            nids_dict = {
                ntype: nids for ntype, nids in blocks[0].srcdata[dgl.NID].items()
                if self.in_dim_dict[ntype] < 0
            }
            h_embed_dict = self.embed_layer(nids_dict)
            h_linear_dict = self.linear_layer(x_dict)
            h_dict = {**h_embed_dict, **h_linear_dict}
            for block, layer in zip(blocks, self.MECCH_layers):
                h_dict, _ = layer(block, h_dict)
            return h_dict

    return E10MECCH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-root", required=True)
    parser.add_argument("--graph", default=str(DEFAULT_GRAPH))
    parser.add_argument("--meta", default=str(DEFAULT_META))
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--max-mp-length", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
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
    from model.MECCH import MECCH as OfficialMECCH
    import utils as official_utils

    E10MECCH = make_model_class(OfficialMECCH)
    meta = read_json(args.meta)
    context, protocol = validate_context(meta)
    graph = dgl.load_graphs(args.graph)[0][0]
    if list(graph.ntypes) != ["paper", "review"]:
        raise ValueError("unexpected node types")
    data = {
        ("paper", "has", "review"): graph.all_edges(etype=("paper", "has", "review")),
        ("review", "about", "paper"): graph.all_edges(etype=("review", "about", "paper")),
    }
    adapted = dgl.heterograph(
        data,
        num_nodes_dict={
            "paper": int(graph.num_nodes("paper")),
            "review": int(graph.num_nodes("review")),
        },
        idtype=torch.int64,
    )
    adapted.nodes["paper"].data["x"] = graph.nodes["paper"].data["feat"][:, :5000].float()
    adapted.nodes["review"].data["x"] = graph.nodes["review"].data["feat"][:, :5000].float()
    adapted.nodes["review"].data["y"] = graph.nodes["review"].data["label"].long()
    train_mask = graph.nodes["review"].data["train_mask"].bool()
    val_mask = graph.nodes["review"].data["val_mask"].bool()
    test_mask = graph.nodes["review"].data["test_mask"].bool()
    labels = graph.nodes["review"].data["label"].long()
    train_ids = torch_nonzero_flat(train_mask)
    val_ids = torch_nonzero_flat(val_mask)
    test_ids = torch_nonzero_flat(test_mask)
    val_y = labels[val_mask].numpy().astype(np.int64)
    test_y = labels[test_mask].numpy().astype(np.int64)
    test_review_ids = test_ids.cpu().numpy().astype(np.int64)
    train_ntype = {"review": train_ids}
    val_ntype = {"review": val_ids}
    test_ntype = {"review": test_ids}

    metapath_args = argparse.Namespace(max_mp_length=int(args.max_mp_length))
    graph_meta, selected_metapaths = official_utils.get_metapath_g(adapted, metapath_args)
    if not selected_metapaths.get("review"):
        raise ValueError("official metapath generator produced no review metapaths")
    in_dim_dict = {"paper": 5000, "review": 5000}
    model_args = {
        "hidden_dim": int(args.hidden_dim), "n_layers": int(args.n_layers),
        "n_heads": int(args.n_heads), "dropout": float(args.dropout),
        "context_encoder": "mean", "use_v": False, "metapath_fusion": "conv",
        "residual": False, "layer_norm": True,
    }
    run_config = {
        "method": "mecch", "method_label": 'MECCH(official code, E8-adapted)',
        "context": context, "protocol": protocol, "seed": int(args.seed),
        "epochs": int(args.epochs), "patience": int(args.patience), "lr": float(args.lr),
        "weight_decay": float(args.weight_decay), "batch_size": int(args.batch_size),
        "max_mp_length": int(args.max_mp_length), "optimizer": "Adam",
        "selection": "(macro_f1 + micro_f1) / 2",
        "loss": "NLL(log_softmax(logits), train review labels)",
        "metapath_args": metapath_args.__dict__, "model_args": model_args,
        "official_root": str(official_root), "graph": str(Path(args.graph).resolve()),
        "graph_sha256": meta.get("graph_sha256"),
        "graph_meta_sha256": sha256_file(args.meta),
        "text_dim_used": 5000, "five_consistency_columns": False,
        "residual": False, "dual_channel": False,
    }
    print("METAPATH_TYPES", len(graph_meta.canonical_etypes),
          "SELECTED_REVIEW", len(selected_metapaths["review"]), flush=True)

    state_path = run_dir / "state.pt"
    seed_everything(int(args.seed))
    model = E10MECCH(
        graph_meta, selected_metapaths, in_dim_dict,
        model_args["hidden_dim"], 2, model_args["n_layers"],
        [model_args["n_heads"]] * model_args["n_layers"],
        dropout=model_args["dropout"], context_encoder=model_args["context_encoder"],
        use_v=model_args["use_v"], metapath_fusion=model_args["metapath_fusion"],
        residual=model_args["residual"], layer_norm=model_args["layer_norm"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    graph_meta = graph_meta.to(device)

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

    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(int(args.n_layers))

    def make_loader(index_dict, shuffle):
        return dgl.dataloading.NodeDataLoader(
            graph_meta, index_dict, sampler, batch_size=int(args.batch_size),
            shuffle=shuffle, drop_last=False, num_workers=0, device=device,
        )

    def train_one_loader():
        return make_loader({key: value.to(device) for key, value in train_ntype.items()}, True)

    def evaluate(val_or_test_ids):
        index_dict = {"review": val_or_test_ids.to(device)}
        loader = make_loader(index_dict, False)
        model.eval()
        logits_list, labels_list, ids_list = [], [], []
        with torch.no_grad():
            for input_nodes, output_nodes, blocks in loader:
                x_dict = blocks[0].srcdata["x"]
                logits = model(blocks, x_dict)["review"]
                y = blocks[-1].dstdata["y"]["review"]
                logits_list.append(logits.detach().cpu().numpy())
                labels_list.append(y.detach().cpu().numpy())
                ids_list.append(output_nodes["review"].detach().cpu().numpy())
        logits = np.concatenate(logits_list, axis=0)
        y_true = np.concatenate(labels_list, axis=0)
        node_ids = np.concatenate(ids_list, axis=0)
        order = np.argsort(node_ids)
        return logits[order], y_true[order], node_ids[order]

    history = list(state["history"])
    completed = int(state["epochs_completed"])
    for epoch in range(completed + 1, int(args.epochs) + 1):
        if state.get("early_stop", False):
            break
        t_epoch = time.time()
        model.train()
        total_loss = 0.0
        n_seen = 0
        train_loader = train_one_loader()
        for input_nodes, output_nodes, blocks in train_loader:
            x_dict = blocks[0].srcdata["x"]
            logits = model(blocks, x_dict)["review"]
            y = blocks[-1].dstdata["y"]["review"]
            loss = F.nll_loss(F.log_softmax(logits, dim=-1), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu().item()) * int(y.numel())
            n_seen += int(y.numel())

        val_logits, val_true, _ = evaluate(val_ids)
        val = binary_metrics(val_true, val_logits)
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
            "epoch": int(epoch), "train_loss": float(total_loss / max(n_seen, 1)),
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
            "EPOCH", epoch, "train_loss %.6f" % (total_loss / max(n_seen, 1)),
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
    test_logits, test_y_loaded, test_node_ids = evaluate(test_ids)
    if not np.array_equal(test_y_loaded, test_y):
        raise ValueError("test label order mismatch")
    test = binary_metrics(test_y, test_logits)
    uid = target_uids(meta, test_node_ids)
    save_test_predictions(
        run_dir / "test_predictions.npz", test_node_ids, uid, test_y, test_logits
    )
    result = {
        "method": "mecch", "method_label": run_config["method_label"],
        "implementation_type": "official MECCH model/objective with E10 data and evaluator adapter",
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
        "config": run_config, "torch_version": torch.__version__, "dgl_version": dgl.__version__,
        "numpy_version": np.__version__,
    }
    finalize_run(run_dir, result, history)
    print(
        "RESULT", "seed", args.seed, "best_epoch", state["best_epoch"],
        "test_auroc %.4f test_macro %.4f" % (test["auroc"], test["macro_f1"]), flush=True
    )


def torch_nonzero_flat(mask):
    return torch.nonzero(mask, as_tuple=False).flatten().long()


if __name__ == "__main__":
    main()
