#!/usr/bin/env python3
import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import dgl
import numpy as np
import torch
import torch.nn.functional as F


E7_ROOT = Path(__file__).resolve().parents[1]
LEGACY = Path("/workspace/trustreview/src/trustreview/training/main_reference/legacy")
sys.path.insert(0, str(LEGACY))
import utils as legacy_utils
from model.MECCH import MECCH

TZ = timezone(timedelta(hours=8))
DEVICE = torch.device("cuda:0")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_args(seed, edge_feature):
    path = E7_ROOT / "original_m4" / "seed_{}".format(seed) / "run_args.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["device"] = DEVICE
    payload["gpu"] = 0
    payload["edge_feature"] = str(edge_feature)
    return argparse.Namespace(**payload), payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default=str(E7_ROOT / "original_inputs"))
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--feat-all", default="/workspace/trustreview/src/trustreview/training/main_reference/inputs/feat_all.npz")
    ap.add_argument("--out", default=str(E7_ROOT / "results" / "E7_original_m4_reproduction.json"))
    args = ap.parse_args()
    t0 = time.time()
    print("CUDA", torch.cuda.is_available(), torch.cuda.get_device_name(0), flush=True)
    prefix = Path(args.prefix)
    datadir = prefix / args.dataset
    datadir.mkdir(parents=True, exist_ok=True)
    link = datadir / "graph.bin"
    target = Path("/workspace/trustreview/src/trustreview/training/main_reference/inputs/all_2type_paper_graph.bin")
    if not link.exists():
        os.symlink(str(target), str(link))

    cfg, raw0 = make_args(0, args.feat_all)
    g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = legacy_utils.load_data_nc(
        args.dataset, prefix=str(prefix), no_text=bool(cfg.no_text), no_ewrite=bool(cfg.no_ewrite),
        no_eabout=bool(cfg.no_eabout), no_ereview=bool(cfg.no_ereview),
        edge_weight="ones", edge_feature=str(args.feat_all),
        edge_feature_cols=cfg.edge_feature_cols)
    print("LOADED", in_dim_dict, out_dim, "test", len(test_nid["review"]), flush=True)
    if in_dim_dict != {"paper": 5000, "review": 5005}:
        raise ValueError("unexpected input dimensions: {}".format(in_dim_dict))

    print("BUILD_METAPATH_START", flush=True)
    g_meta, selected_metapaths = legacy_utils.get_metapath_g(g, cfg)
    print("BUILD_METAPATH_DONE", g_meta, "target_metapaths", {k: len(v) for k, v in selected_metapaths.items()}, flush=True)
    g_meta = g_meta.to(DEVICE)
    test_nid_dev = {k: v.to(DEVICE) for k, v in test_nid.items()}
    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(cfg.n_layers)
    test_loader = dgl.dataloading.NodeDataLoader(
        g_meta, test_nid_dev, sampler, batch_size=int(cfg.batch_size), shuffle=False,
        drop_last=False, num_workers=0, device=DEVICE)
    print("DATALOADER_READY", flush=True)

    results = []
    all_passed = True
    for seed in range(10):
        ts = time.time()
        cfg_s, raw_s = make_args(seed, args.feat_all)
        if int(raw_s["seed"]) != seed:
            raise ValueError("seed mismatch")
        seed_everything(seed)
        model = MECCH(
            g_meta, selected_metapaths, in_dim_dict, int(cfg_s.hidden_dim), out_dim,
            int(cfg_s.n_layers), [int(cfg_s.n_heads)] * int(cfg_s.n_layers),
            dropout=float(cfg_s.dropout), context_encoder=cfg_s.context_encoder,
            use_v=bool(cfg_s.use_v), metapath_fusion=cfg_s.metapath_fusion,
            residual=bool(cfg_s.residual), layer_norm=bool(cfg_s.layer_norm))
        ckpt_path = E7_ROOT / "original_m4" / "seed_{}".format(seed) / "checkpoint.pt"
        state = torch.load(str(ckpt_path), map_location="cpu")
        model.load_state_dict(state)
        model.to(DEVICE)
        model.eval()
        model.zero_grad(set_to_none=True)
        logits_list, labels_list, nids_list = [], [], []
        with torch.no_grad():
            for input_nodes, output_nodes, blocks in test_loader:
                x = blocks[0].srcdata["x"]
                logits_dict = model(blocks, x)
                logits_list.append(logits_dict["review"].detach().cpu().numpy())
                labels_list.append(blocks[-1].dstdata["y"]["review"].detach().cpu().numpy())
                nids_list.append(output_nodes["review"].detach().cpu().numpy())
        logits = np.concatenate(logits_list, axis=0).astype(np.float32)
        y_true = np.concatenate(labels_list, axis=0).astype(np.int64)
        node_id = np.concatenate(nids_list, axis=0).astype(np.int64)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = (probs / probs.sum(axis=1, keepdims=True)).astype(np.float32)
        ref = np.load(E7_ROOT / "original_m4" / "seed_{}".format(seed) / "test_predictions.npz",
                      allow_pickle=False)
        rid = ref["node_id"].astype(np.int64)
        rlog = ref["logits"].astype(np.float32)
        rprob = ref["prob"].astype(np.float32)
        if not np.array_equal(rid, node_id):
            raise ValueError("seed {} node_id order mismatch".format(seed))
        if not np.array_equal(ref["label"].astype(np.int64), y_true):
            raise ValueError("seed {} label mismatch".format(seed))
        dlog = float(np.max(np.abs(logits.astype(np.float64) - rlog.astype(np.float64))))
        dprob = float(np.max(np.abs(probs.astype(np.float64) - rprob.astype(np.float64))))
        mism = int(np.count_nonzero(logits.argmax(axis=1) != rlog.argmax(axis=1)))
        row = {
            "seed": seed, "checkpoint_sha256": sha256_file(str(ckpt_path)),
            "n_test": int(len(node_id)), "node_id_order_equal": True,
            "max_abs_logits": dlog, "max_abs_prob": dprob, "argmax_mismatch": mism,
            "prediction_ulps": int(np.spacing(np.array(max(dlog, 1e-30), dtype=np.float32))),
            "seconds": round(time.time() - ts, 2), "passed": bool(dlog <= 1e-4 and dprob <= 1e-5 and mism == 0),
        }
        results.append(row)
        all_passed = all_passed and row["passed"]
        print("SEED_DONE", json.dumps(row), flush=True)
        del model, state
        gc.collect()
        torch.cuda.empty_cache()

    payload = {
        "created_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "all_passed": bool(all_passed),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "dgl": dgl.__version__,
        "in_dim_dict": in_dim_dict, "out_dim": out_dim,
        "g_meta_nodes": int(sum(g_meta.num_nodes(t) for t in g_meta.ntypes)),
        "g_meta_edges": int(sum(g_meta.num_edges(e) for e in g_meta.canonical_etypes)),
        "n_metapaths": int(sum(len(v) for v in selected_metapaths.values())),
        "seeds": results, "elapsed_seconds": round(time.time() - t0, 2),
    }
    out = Path(args.out)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("ORIGINAL_M4_REPRODUCTION_RESULT", json.dumps({"all_passed": all_passed, "seeds": results,
          "elapsed_seconds": payload["elapsed_seconds"]}, ensure_ascii=False), flush=True)
    if not all_passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
