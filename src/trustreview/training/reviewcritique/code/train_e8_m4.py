#!/usr/bin/env python3
import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import dgl
import numpy as np
import torch
import torch.nn.functional as F


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu(v) for v in obj)
    return obj


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_namespace():
    # Frozen M4 settings from the first-stage run_args.json.
    vals = {
        "ablation": False, "batch_size": 128, "context_encoder": "mean", "dropout": 0.5,
        "early_stopping_mode": "score", "gpu": 0, "hidden_dim": 64, "layer_norm": True,
        "lr": 0.005, "max_mp_length": 4, "metapath_fusion": "conv", "n_epochs": 500,
        "n_heads": 8, "n_layers": 2, "n_neighbor_samples": 0, "no_eabout": False,
        "no_ereview": False, "no_ewrite": False, "no_text": False, "patience": 50,
        "residual": True, "seed": 0, "task": "node_classification", "use_v": False,
        "weight_decay": 0.001, "edge_weight": "ones", "edge_feature": "none",
        "edge_feature_cols": "z", "edge_tau": 1.0, "learnable_ref": False,
    }
    return argparse.Namespace(**vals)


def model_cfg(args):
    return {
        "hidden_dim": args.hidden_dim, "n_layers": args.n_layers,
        "n_heads": args.n_heads, "dropout": args.dropout,
        "context_encoder": args.context_encoder, "use_v": args.use_v,
        "metapath_fusion": args.metapath_fusion, "residual": args.residual,
        "layer_norm": args.layer_norm, "batch_size": args.batch_size,
        "lr": args.lr, "weight_decay": args.weight_decay, "n_epochs": args.n_epochs,
        "patience": args.patience, "early_stopping_mode": args.early_stopping_mode,
        "max_mp_length": args.max_mp_length, "no_text": args.no_text,
        "no_eabout": args.no_eabout, "no_ereview": args.no_ereview, "no_ewrite": args.no_ewrite,
    }


class LegacyLoader:
    def __init__(self, legacy_root):
        sys.path.insert(0, str(legacy_root))
        import utils as legacy_utils
        from model.MECCH import MECCH
        self.utils = legacy_utils
        self.MECCH = MECCH


def make_model(loader, g_meta, selected_metapaths, in_dim_dict, out_dim, args, device):
    return loader.MECCH(
        g_meta, selected_metapaths, in_dim_dict, int(args.hidden_dim), out_dim,
        int(args.n_layers), [int(args.n_heads)] * int(args.n_layers),
        dropout=float(args.dropout), context_encoder=args.context_encoder,
        use_v=bool(args.use_v), metapath_fusion=args.metapath_fusion,
        residual=bool(args.residual), layer_norm=bool(args.layer_norm),
    ).to(device)


def eval_loader(model, loader, target="review", want_loss=False):
    model.eval()
    logits_list, labels_list, ids_list = [], [], []
    total_loss = 0.0
    n_seen = 0
    with torch.no_grad():
        for input_nodes, output_nodes, blocks in loader:
            x = blocks[0].srcdata["x"]
            logits = model(blocks, x)[target]
            labels = blocks[-1].dstdata["y"][target]
            if want_loss:
                total_loss += float(F.nll_loss(F.log_softmax(logits, dim=-1), labels, reduction="sum").item())
            logits_list.append(logits.detach().cpu().numpy())
            labels_list.append(labels.detach().cpu().numpy())
            ids_list.append(output_nodes[target].detach().cpu().numpy())
            n_seen += int(labels.numel())
    logits = np.concatenate(logits_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    ids = np.concatenate(ids_list, axis=0)
    from experiment.utils import classification_scores
    acc, auroc, macro_f1, micro_f1 = classification_scores(labels, logits)
    out = {"accuracy": float(acc), "auroc": float(auroc), "macro_f1": float(macro_f1),
           "micro_f1": float(micro_f1), "n": int(len(labels))}
    if want_loss:
        out["nll"] = float(total_loss / max(n_seen, 1))
    return out, logits, labels, ids


def write_result(run_dir, result, model, state):
    result = dict(result)
    result["run_dir"] = str(run_dir)
    result["state_sha256"] = sha256_file(run_dir / "state.pt")
    with (run_dir / "result.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with (run_dir / "complete.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump({"complete": True, "result": str(run_dir / "result.json")}, f)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-prefix", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--legacy-root", default="/workspace/trustreview/src/trustreview/training/main_reference/legacy")
    ap.add_argument("--n-epochs", type=int, default=500)
    ap.add_argument("--smoke", action="store_true")
    args_in = ap.parse_args()
    torch.set_num_threads(4)
    run_dir = Path(args_in.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "complete.json").exists() and (run_dir / "result.json").exists():
        print("ALREADY_COMPLETE", run_dir, flush=True)
        return
    t0 = time.time()
    args = make_namespace()
    args.seed = int(args_in.seed)
    args.n_epochs = int(args_in.n_epochs)
    loader = LegacyLoader(args_in.legacy_root)
    device = torch.device("cuda:0")
    seed_everything(args.seed)

    g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = loader.utils.load_data_nc(
        args_in.dataset, prefix=args_in.data_prefix, no_text=False, no_ewrite=False,
        no_eabout=False, no_ereview=False, edge_weight="ones", edge_feature="none",
        edge_feature_cols="z"
    )
    assert in_dim_dict == {"paper": 5000, "review": 5005}, in_dim_dict
    assert out_dim == 2, out_dim
    g_meta, selected_metapaths = loader.utils.get_metapath_g(g, args)
    del g
    model = make_model(loader, g_meta, selected_metapaths, in_dim_dict, out_dim, args, device)
    g_meta = g_meta.to(device)
    for d in (train_nid, val_nid, test_nid):
        for k in d:
            d[k] = d[k].to(device)
    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(args.n_layers)
    train_loader = dgl.dataloading.NodeDataLoader(
        g_meta, train_nid, sampler, batch_size=args.batch_size, shuffle=True,
        drop_last=False, num_workers=0, device=device)
    val_loader = dgl.dataloading.NodeDataLoader(
        g_meta, val_nid, sampler, batch_size=args.batch_size, shuffle=False,
        drop_last=False, num_workers=0, device=device)
    test_loader = dgl.dataloading.NodeDataLoader(
        g_meta, test_nid, sampler, batch_size=args.batch_size, shuffle=False,
        drop_last=False, num_workers=0, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    state_path = run_dir / "state.pt"
    state = None
    if state_path.exists():
        state = torch.load(str(state_path), map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"]["torch"])
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        print("RESUMED", state["epochs_completed"], "best", state["best_epoch"], flush=True)
    else:
        state = {
            "schema": 1, "context": args_in.data_prefix, "dataset": args_in.dataset,
            "seed": args.seed, "epochs_completed": 0, "early_stop": False,
            "best_epoch": -1, "best_score": float("-inf"), "best_val": None,
            "best_model": None, "best_counter": 0, "history": [], "elapsed_seconds": 0.0,
            "config": model_cfg(args),
        }
    start = int(state["epochs_completed"])
    if args_in.smoke:
        assert args.n_epochs <= 3
        state["smoke"] = True
    if not state.get("early_stop", False) and start < args.n_epochs:
        for epoch in range(start, args.n_epochs):
            t_ep = time.time()
            model.train()
            total = 0.0
            n_batches = 0
            for input_nodes, output_nodes, blocks in train_loader:
                x = blocks[0].srcdata["x"]
                logits = model(blocks, x)["review"]
                y = blocks[-1].dstdata["y"]["review"]
                loss = F.nll_loss(F.log_softmax(logits, dim=-1), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach().item())
                n_batches += 1
            val, _, _, _ = eval_loader(model, val_loader, want_loss=True)
            quantity = (val["macro_f1"] + val["micro_f1"]) / 2.0
            improved = quantity > state["best_score"]
            if improved:
                state["best_score"] = float(quantity)
                state["best_epoch"] = epoch
                state["best_val"] = val
                state["best_model"] = to_cpu(model.state_dict())
            else:
                state["best_counter"] = int(state.get("best_counter", 0)) + 1
            state["epochs_completed"] = epoch + 1
            state["history"].append({
                "epoch": epoch, "train_loss": total / max(n_batches, 1),
                "val": val, "val_selection": quantity, "best": bool(improved),
                "best_counter": int(state.get("best_counter", 0)),
                "epoch_seconds": round(time.time() - t_ep, 3),
            })
            if improved:
                state["best_counter"] = 0
            if (not improved) and state["best_counter"] >= args.patience:
                state["early_stop"] = True
            state["elapsed_seconds"] = float(state.get("elapsed_seconds", 0.0)) + (time.time() - t_ep)
            state["model"] = to_cpu(model.state_dict())
            state["optimizer"] = to_cpu(optimizer.state_dict())
            state["rng"] = {
                "torch": torch.get_rng_state().clone(),
                "cuda": [x.cpu().clone() for x in torch.cuda.get_rng_state_all()],
                "python": random.getstate(), "numpy": np.random.get_state(),
            }
            state["wall_seconds"] = round(time.time() - t0, 3)
            atomic_save(state, state_path)
            print("EPOCH", epoch, "train_loss %.6f" % (total/max(n_batches,1)),
                  "val_acc %.4f val_auroc %.4f val_macro %.4f val_micro %.4f" %
                  (val["accuracy"], val["auroc"], val["macro_f1"], val["micro_f1"]),
                  "best", improved, "best_epoch", state["best_epoch"], "counter",
                  state["best_counter"], "elapsed %.1f" % (time.time()-t0), flush=True)
            if state["early_stop"]:
                print("EARLY_STOP", epoch, flush=True)
                break

    # Evaluate the validation-selected model on test once.
    model.load_state_dict(state["best_model"])
    model.eval()
    test, logits, labels, ids = eval_loader(model, test_loader, want_loss=False)
    meta_path = Path(args_in.data_prefix) / args_in.dataset / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    target_order = meta["target_order"]
    review_uid = np.asarray([target_order[int(i) - meta["target_node_base"]] for i in ids], dtype=object)
    z = logits - logits.max(axis=1, keepdims=True)
    prob = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    np.savez(run_dir / "test_predictions.npz", review_uid=review_uid, node_id=ids.astype(np.int64),
             logits=logits.astype(np.float32), prob=prob.astype(np.float32), label=labels.astype(np.int64))
    hist = pd.DataFrame([{"epoch": h["epoch"], "train_loss": h["train_loss"],
                          **{f"val_{k}": v for k, v in h["val"].items()},
                          "val_selection": h["val_selection"], "improved": h["best"],
                          "counter": h["best_counter"]} for h in state["history"]])
    hist.to_csv(run_dir / "history.csv", index=False)
    result = {
        "context_dir": args_in.data_prefix, "dataset": args_in.dataset, "seed": args.seed,
        "epochs_completed": int(state["epochs_completed"]), "early_stop": bool(state["early_stop"]),
        "best_epoch": int(state["best_epoch"]), "best_score": float(state["best_score"]),
        "best_val": state["best_val"], "test": test,
        "test_n": int(len(labels)), "test_pos": int(labels.sum()),
        "elapsed_seconds": float(state.get("elapsed_seconds", 0.0)),
        "wall_seconds": round(time.time()-t0, 3), "smoke": bool(args_in.smoke),
        "graph_meta_sha256": sha256_file(meta_path),
        "graph_sha256": meta["graph_sha256"],
        "config": state["config"],
    }
    write_result(run_dir, result, model, state)
    print("RESULT", json.dumps({k: result[k] for k in
          ("seed", "epochs_completed", "early_stop", "best_epoch", "best_score", "test", "elapsed_seconds")},
          ensure_ascii=False), flush=True)


if __name__ == "__main__":
    # Delayed import: pandas used only at final reporting.
    import pandas as pd
    main()
