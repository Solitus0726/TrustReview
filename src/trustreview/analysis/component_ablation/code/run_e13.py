#!/usr/bin/env python3
import argparse
import contextlib
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import dgl
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORE = HERE.parents[2] / "core"
sys.path.insert(0, str(CORE))

from utils import load_data_nc, get_metapath_g
from model.MECCH import MECCH
from experiment.utils import classification_scores
from experiment.node_classification import node_classification_minibatch


VARIANTS = {
    "full": {
        "label": "TrustReview (Full), matched V100 retrain",
        "change": "no architectural change; required after the A100-to-V100 gate failed numerically",
    },
    "A1_no_consistency": {
        "label": "w/o consistency cues",
        "change": "remove last five consistency columns from review input",
    },
    "A2_no_cross_review": {
        "label": "w/o cross-review context",
        "change": "replace metapath context by each node's own previous representation",
    },
    "A3_no_tfidf": {
        "label": "w/o TF-IDF text features",
        "change": "zero first 5,000 TF-IDF dimensions for paper and review",
    },
    "A4_no_gated_residual": {
        "label": "w/o gated residual",
        "change": "set residual=False so h=u at both layers",
    },
}

DATASET = "all_2type_paper"
FEATURE_COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)


def make_args(seed, data_root, n_epochs=500, patience=50):
    return argparse.Namespace(
        model="MECCH",
        dataset=DATASET,
        task="node_classification",
        gpu=0,
        seed=int(seed),
        repeat=1,
        context_encoder="mean",
        use_v=False,
        metapath_fusion="conv",
        residual=True,
        layer_norm=True,
        hidden_dim=64,
        n_heads=8,
        n_layers=2,
        dropout=0.5,
        n_neighbor_samples=0,
        batch_size=128,
        lr=0.005,
        weight_decay=0.001,
        n_epochs=int(n_epochs),
        patience=int(patience),
        early_stopping_mode="score",
        max_mp_length=4,
        edge_weight="ones",
        edge_feature=str(Path(data_root) / "arm_weights" / "feat_all.npz"),
        edge_feature_cols=FEATURE_COLS,
        no_text=False,
        no_ewrite=False,
        no_eabout=False,
        no_ereview=False,
        ablation=False,
        learnable_ref=False,
        learnable_ref_dim=0,
        data_root=str(data_root),
    )


class SelfContextEncoder(nn.Module):
    # A2 only: each destination keeps its own previous-layer representation.
    def forward(self, block, h_dict, metapath_str):
        _, _, dst_ntype = block.to_canonical_etype(metapath_str)
        return block.dstnodes[dst_ntype].data["h_dst"]


def input_audit(g):
    out = {}
    for ntype in ("paper", "review"):
        x = g.nodes[ntype].data["x"].detach().cpu()
        row = {
            "shape": list(x.shape),
            "first5000_all_zero": bool((x[:, :5000] == 0).all()) if x.shape[1] >= 5000 else None,
            "first5000_abs_sum": float(x[:, :5000].abs().sum()) if x.shape[1] >= 5000 else None,
        }
        if ntype == "review" and x.shape[1] == 5005:
            row["last5_abs_sum"] = float(x[:, 5000:].abs().sum())
        out[ntype] = row
    return out


def load_variant_data(args, variant):
    g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = load_data_nc(
        args.dataset,
        prefix=args.data_root,
        no_text=args.no_text,
        no_ewrite=args.no_ewrite,
        no_eabout=args.no_eabout,
        no_ereview=args.no_ereview,
        edge_weight=args.edge_weight,
        edge_feature=args.edge_feature,
        edge_feature_cols=args.edge_feature_cols,
    )
    if variant == "A1_no_consistency":
        x = g.nodes["review"].data["x"]
        if x.shape[1] != 5005:
            raise ValueError("A1 expects review input dim 5005, got %s" % str(x.shape))
        g.nodes["review"].data["x"] = x[:, :5000].contiguous()
        in_dim_dict["review"] = 5000
    elif variant == "A3_no_tfidf":
        xp = g.nodes["paper"].data["x"].clone()
        xr = g.nodes["review"].data["x"].clone()
        if xp.shape[1] != 5000 or xr.shape[1] != 5005:
            raise ValueError("A3 unexpected input dims %s %s" % (str(xp.shape), str(xr.shape)))
        xp[:, :5000] = 0
        xr[:, :5000] = 0
        g.nodes["paper"].data["x"] = xp
        g.nodes["review"].data["x"] = xr
    return g, in_dim_dict, out_dim, train_nid, val_nid, test_nid


def build_model(args, g, metapaths, in_dim_dict, out_dim, variant):
    model = MECCH(
        g,
        metapaths,
        in_dim_dict,
        int(args.hidden_dim),
        out_dim,
        int(args.n_layers),
        [int(args.n_heads)] * int(args.n_layers),
        dropout=float(args.dropout),
        context_encoder=args.context_encoder,
        use_v=bool(args.use_v),
        metapath_fusion=args.metapath_fusion,
        residual=bool(args.residual),
        layer_norm=bool(args.layer_norm),
    )
    if variant == "A2_no_cross_review":
        n_replaced = 0
        for layer in model.MECCH_layers:
            for key in list(layer.context_encoders.keys()):
                layer.context_encoders[key] = SelfContextEncoder()
                n_replaced += 1
        if n_replaced != 2 * args.n_layers:
            raise RuntimeError("A2 expected %d context encoders, got %d" % (2 * args.n_layers, n_replaced))
    return model


def source_manifest():
    files = [
        HERE / "run_e13.py",
        LEGACY / "utils.py",
        LEGACY / "model" / "MECCH.py",
        LEGACY / "model" / "modules.py",
        LEGACY / "model" / "utils.py",
        LEGACY / "experiment" / "utils.py",
        LEGACY / "experiment" / "node_classification.py",
    ]
    return {str(p.relative_to(HERE)): sha256_file(p) for p in files}


def system_info():
    info = {
        "python": sys.version.split()[0],
        "torch": th.__version__,
        "torch_cuda": getattr(th.version, "cuda", None),
        "dgl": getattr(dgl, "__version__", None),
        "cuda_available": bool(th.cuda.is_available()),
        "cuda_device_count": th.cuda.device_count() if th.cuda.is_available() else 0,
    }
    if th.cuda.is_available():
        info.update(
            device_name=th.cuda.get_device_name(0),
            device_capability=list(th.cuda.get_device_capability(0)),
        )
    return info


def parse_console_log(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    rows = []
    pat = re.compile(
        r"Epoch\s+(\d+)\s+\|\s+Val_Acc\s+([0-9.]+)\s+\|\s+Val_AUROC\s+([0-9.]+)\s+\|"
        r"\s+Macro-F1\s+([0-9.]+)\s+\|\s+Micro-F1\s+([0-9.]+)\s+\|\s+Val_Loss\s+([0-9.]+)"
    )
    for m in pat.finditer(text):
        epoch, vacc, vauroc, vmacro, vmicro, vloss = m.groups()
        rows.append(
            {
                "epoch": int(epoch),
                "val_accuracy": float(vacc),
                "val_auroc": float(vauroc),
                "val_macro_f1": float(vmacro),
                "val_micro_f1": float(vmicro),
                "val_loss": float(vloss),
                "val_score": (float(vmacro) + float(vmicro)) / 2.0,
            }
        )
    return rows


def write_history(path, rows):
    if not rows:
        raise RuntimeError("No validation history parsed from console log")
    cols = ["epoch", "val_accuracy", "val_auroc", "val_macro_f1", "val_micro_f1", "val_loss", "val_score"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(cols) + "\n")
        for row in rows:
            f.write(",".join(str(row[c]) for c in cols) + "\n")


def parse_result_txt(path):
    vals = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            vals[k.strip()] = v.strip()
    return vals


def command_train(args):
    variant = args.variant
    outdir = Path(args.out_dir)
    if variant not in VARIANTS:
        raise ValueError("unknown variant %s" % variant)
    if outdir.exists() and not args.force:
        raise SystemExit("output exists; use --force to replace: %s" % outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    console = outdir / "console.log"

    args = make_args(args.seed, args.data_root, n_epochs=args.epochs, patience=args.patience)
    args.device = th.device("cuda:0" if th.cuda.is_available() else "cpu")
    args.residual = variant != "A4_no_gated_residual"
    set_seed(args.seed)
    t0 = time.time()
    with open(console, "w", encoding="utf-8") as logf:
        with contextlib.redirect_stdout(logf):
            print("E13 variant", variant, VARIANTS[variant], "seed", args.seed, flush=True)
            print("EFFECTIVE_SUBSET", flush=True)
            g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = load_variant_data(args, variant)
            audit = input_audit(g)
            print("INPUT_AUDIT", json.dumps(audit, sort_keys=True), flush=True)
            g_meta, selected_metapaths = get_metapath_g(g, args)
            print("METAPATHS", json.dumps({k: list(v) for k, v in selected_metapaths.items()}), flush=True)
            model = build_model(args, g_meta, selected_metapaths, in_dim_dict, out_dim, variant)
            print("N_PARAMS", sum(p.numel() for p in model.parameters()), flush=True)
            result_pair = node_classification_minibatch(
                model, g_meta, train_nid, val_nid, test_nid, outdir, args
            )
            print("TRAIN_RETURN", list(result_pair), flush=True)

    rows = parse_console_log(console)
    write_history(outdir / "history.csv", rows)
    rt = parse_result_txt(outdir / "result.txt")
    z = np.load(outdir / "test_predictions.npz", allow_pickle=True)
    y = z["label"]
    logits = z["logits"]
    test_acc, test_auroc, test_macro, test_micro = classification_scores(y, logits)
    best_epoch = -1
    best = -1e300
    counter = 0
    for row in rows:
        if row["val_score"] < best:
            counter += 1
        else:
            best = row["val_score"]
            best_epoch = row["epoch"]
            counter = 0
    result = {
        "variant_id": variant,
        "variant_label": VARIANTS[variant]["label"],
        "variant_change": VARIANTS[variant]["change"],
        "seed": int(args.seed),
        "test": {
            "accuracy": float(test_acc),
            "auroc": float(test_auroc),
            "macro_f1": float(test_macro),
            "micro_f1": float(test_micro),
            "n": int(len(y)),
            "n_pos": int(y.sum()),
        },
        "epochs_completed": len(rows),
        "best_epoch": int(best_epoch),
        "best_val_score": float(best),
        "wall_seconds": float(rt["WallSeconds"]),
        "result_txt": rt,
        "total_command_seconds": round(time.time() - t0, 3),
    }
    config = vars(args).copy()
    config.pop("device", None)
    config.update(
        variant_id=variant,
        variant_label=VARIANTS[variant]["label"],
        variant_change=VARIANTS[variant]["change"],
        context_encoder_effective=("self" if variant == "A2_no_cross_review" else args.context_encoder),
        input_audit=audit,
    )
    write_json(outdir / "config.json", config)
    write_json(outdir / "result.json", result)
    write_json(
        outdir / "provenance.json",
        {
            "variant_id": variant,
            "seed": int(args.seed),
            "system": system_info(),
            "source_sha256": source_manifest(),
            "data": {
                "graph_sha256": sha256_file(Path(args.data_root) / DATASET / "graph.bin"),
                "feature_sha256": sha256_file(args.edge_feature),
            },
            "test_predictions_sha256": sha256_file(outdir / "test_predictions.npz"),
        },
    )
    write_json(
        outdir / "complete.json",
        {"complete": True, "result": str(outdir / "result.json"), "variant": variant, "seed": int(args.seed)},
    )
    print("E13_DONE", variant, args.seed, result["test"], flush=True)


def make_test_loader(g_meta, test_nid, device, batch_size=128):
    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(2)
    return dgl.dataloading.NodeDataLoader(
        g_meta,
        test_nid,
        sampler,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        device=device,
    )


def forward_test(model, loader, device):
    model.eval()
    logits_list, labels, ids = [], [], []
    with th.no_grad():
        for input_nodes, output_nodes, blocks in loader:
            x = blocks[0].srcdata["x"]
            logits = model(blocks, x)["review"]
            y = blocks[-1].dstdata["y"]["review"]
            logits_list.append(logits.detach().cpu().numpy())
            labels.append(y.detach().cpu().numpy())
            ids.append(output_nodes["review"].detach().cpu().numpy())
    return np.concatenate(logits_list), np.concatenate(labels), np.concatenate(ids)


def command_gate(args):
    ref = Path(args.reference_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    args_ns = make_args(0, args.data_root)
    args_ns.device = th.device("cuda:0" if th.cuda.is_available() else "cpu")
    g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = load_variant_data(args_ns, "full")
    g_meta, selected = get_metapath_g(g, args_ns)
    model = build_model(args_ns, g_meta, selected, in_dim_dict, out_dim, "full").to(args_ns.device)
    loader = make_test_loader(g_meta, test_nid, args_ns.device)
    records = []
    for seed in range(5):
        d = ref / ("seed_%d" % seed)
        state = th.load(str(d / "checkpoint.pt"), map_location="cpu")
        missing = model.load_state_dict(state, strict=True)
        if missing.missing_keys or missing.unexpected_keys:
            raise RuntimeError("state_dict mismatch: %s" % str(missing))
        logits, labels, ids = forward_test(model, loader, args_ns.device)
        exp = np.load(d / "test_predictions.npz", allow_pickle=True)
        exp_logits = exp["logits"].astype(np.float32)
        exp_labels = exp["label"].astype(np.int64)
        exp_ids = exp["node_id"].astype(np.int64)
        pred = np.argmax(logits, axis=1)
        exp_pred = np.argmax(exp_logits, axis=1)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = probs / probs.sum(axis=1, keepdims=True)
        rec = classification_scores(labels, logits)
        exm = classification_scores(exp_labels, exp_logits)
        rec_probs = np.array([rec[0], rec[1], rec[2], rec[3]], dtype=float)
        exm_probs = np.array([exm[0], exm[1], exm[2], exm[3]], dtype=float)
        recd = {
            "seed": seed,
            "node_ids_equal": bool(np.array_equal(ids, exp_ids)),
            "labels_equal": bool(np.array_equal(labels, exp_labels)),
            "n": int(len(labels)),
            "max_abs_logit_diff": float(np.max(np.abs(logits - exp_logits))),
            "evidence": {
                "accuracy": rec[0], "auroc": rec[1], "macro_f1": rec[2], "micro_f1": rec[3]
            },
            "expected_from_npz": {
                "accuracy": exm[0], "auroc": exm[1], "macro_f1": exm[2], "micro_f1": exm[3]
            },
            "max_abs_metric_diff": float(np.max(np.abs(rec_probs - exm_probs))),
            "prediction_mismatch_count": int(np.count_nonzero(pred != exp_pred)),
            "max_abs_prob_diff": float(np.max(np.abs(probs - exp["prob"]))),
        }
        recd["passed"] = bool(
            recd["node_ids_equal"] and recd["labels_equal"] and recd["max_abs_logit_diff"] <= args.logit_atol
            and recd["prediction_mismatch_count"] == 0
        )
        records.append(recd)
        print(json.dumps(recd, ensure_ascii=False), flush=True)
    summary = {
        "n_seeds": 5,
        "all_passed": all(r["passed"] for r in records),
        "logit_atol": args.logit_atol,
        "max_abs_logit_diff": max(r["max_abs_logit_diff"] for r in records),
        "max_abs_prob_diff": max(r["max_abs_prob_diff"] for r in records),
        "max_abs_metric_diff": max(r["max_abs_metric_diff"] for r in records),
        "prediction_mismatch_total": sum(r["prediction_mismatch_count"] for r in records),
        "records": records,
        "system": system_info(),
        "data_hashes": {
            "graph_sha256": sha256_file(Path(args.data_root) / DATASET / "graph.bin"),
            "feature_sha256": sha256_file(args_ns.edge_feature),
        },
        "source_sha256": source_manifest(),
    }
    write_json(out / "gate_report.json", summary)
    print("GATE_PASSED" if summary["all_passed"] else "GATE_FAILED", summary["max_abs_logit_diff"])
    if not summary["all_passed"]:
        raise SystemExit(2)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    tr.add_argument("--seed", required=True, type=int)
    tr.add_argument("--out-dir", required=True)
    tr.add_argument("--data-root", default=str(ROOT / "data"))
    tr.add_argument("--epochs", type=int, default=500)
    tr.add_argument("--patience", type=int, default=50)
    tr.add_argument("--force", action="store_true")
    tr.set_defaults(func=command_train)
    ga = sub.add_parser("gate")
    ga.add_argument("--out-dir", default=str(ROOT / "results" / "gate"))
    ga.add_argument("--reference-root", default=str(ROOT / "reference" / "full_2t"))
    ga.add_argument("--data-root", default=str(ROOT / "data"))
    ga.add_argument("--logit-atol", type=float, default=1e-5)
    ga.set_defaults(func=command_gate)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
