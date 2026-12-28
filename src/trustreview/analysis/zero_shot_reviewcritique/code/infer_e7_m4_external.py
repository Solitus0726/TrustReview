#!/usr/bin/env python3
import argparse
import gc
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch


E7_ROOT = Path(__file__).resolve().parents[1]
LEGACY = Path("/workspace/trustreview/src/trustreview/training/main_reference/legacy")
sys.path.insert(0, str(LEGACY))
import utils as legacy_utils
from model.MECCH import MECCH

TZ = timezone(timedelta(hours=8))
DEVICE = torch.device("cuda:0")
COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--external-prefix", default=str(E7_ROOT / "work" / "external_raw"))
    ap.add_argument("--external-feat", default=str(E7_ROOT / "work" / "E7_external_features.npz"))
    ap.add_argument("--manifest", default=str(E7_ROOT / "results" / "E7_external_manifest.csv"))
    ap.add_argument("--results", default=str(E7_ROOT / "results"))
    args = ap.parse_args()
    results_dir = Path(args.results)
    for name in ("E7_preflight_original.json", "E7_original_m4_reproduction.json"):
        p = results_dir / name
        if not p.exists():
            raise FileNotFoundError(str(p))
        obj = json.loads(p.read_text(encoding="utf-8"))
        if not obj.get("all_passed", False):
            raise ValueError("preflight gate failed: " + name)
    graph_audit = json.loads((results_dir / "E7_external_graph_audit.json").read_text(encoding="utf-8"))
    if (graph_audit.get("n_papers") != 100 or graph_audit.get("n_reviews") != 380 or
            graph_audit.get("external_tfidf_shape_paper") != [100, 5000] or
            graph_audit.get("external_tfidf_shape_review") != [380, 5000] or
            graph_audit.get("external_tfidf_empty_paper_rows") != 0 or
            graph_audit.get("external_tfidf_empty_review_rows") != 0):
        raise ValueError("external graph audit failed")
    t0 = time.time()
    manifest = pd.read_csv(args.manifest)
    if len(manifest) != 380 or int(manifest.expert_label.sum()) != 272:
        raise ValueError("external manifest count mismatch")

    raw0 = json.loads((E7_ROOT / "original_m4" / "seed_0" / "run_args.json").read_text(encoding="utf-8"))
    raw0["device"] = DEVICE
    raw0["gpu"] = 0
    raw0["edge_feature"] = str(args.external_feat)
    cfg = argparse.Namespace(**raw0)
    print("M4_EXTERNAL_LOAD_START", flush=True)
    g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = legacy_utils.load_data_nc(
        "reviewcritique", prefix=str(args.external_prefix), no_text=bool(cfg.no_text),
        no_ewrite=bool(cfg.no_ewrite), no_eabout=bool(cfg.no_eabout), no_ereview=bool(cfg.no_ereview),
        edge_weight="ones", edge_feature=str(args.external_feat), edge_feature_cols=COLS)
    if in_dim_dict != {"paper": 5000, "review": 5005} or out_dim != 2:
        raise ValueError("unexpected external dims: {} {}".format(in_dim_dict, out_dim))
    if len(test_nid["review"]) != 380:
        raise ValueError("expected 380 external test reviews")
    print("M4_EXTERNAL_LOADED", in_dim_dict, out_dim, "test", len(test_nid["review"]), flush=True)
    g_meta, selected_metapaths = legacy_utils.get_metapath_g(g, cfg)
    print("M4_EXTERNAL_METAPATH", g_meta, "n_metapaths", sum(len(v) for v in selected_metapaths.values()), flush=True)
    g_meta = g_meta.to(DEVICE)
    test_nid_dev = {k: v.to(DEVICE) for k, v in test_nid.items()}
    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(int(cfg.n_layers))
    loader = dgl.dataloading.NodeDataLoader(
        g_meta, test_nid_dev, sampler, batch_size=int(cfg.batch_size), shuffle=False, drop_last=False,
        num_workers=0, device=DEVICE)

    all_logits, all_probs, all_nids, all_labels = [], [], [], []
    seed_rows = []
    for seed in range(10):
        ts = time.time()
        run = json.loads((E7_ROOT / "original_m4" / "seed_{}".format(seed) / "run_args.json").read_text(encoding="utf-8"))
        check_keys = ["hidden_dim", "n_layers", "n_heads", "dropout", "context_encoder", "use_v",
                      "metapath_fusion", "residual", "layer_norm", "batch_size", "n_neighbor_samples",
                      "max_mp_length", "edge_feature_cols"]
        for k in check_keys:
            if run[k] != raw0[k]:
                raise ValueError("seed {} run_args differs on {}".format(seed, k))
        seed_everything(seed)
        model = MECCH(
            g_meta, selected_metapaths, in_dim_dict, int(cfg.hidden_dim), out_dim, int(cfg.n_layers),
            [int(cfg.n_heads)] * int(cfg.n_layers), dropout=float(cfg.dropout),
            context_encoder=cfg.context_encoder, use_v=bool(cfg.use_v), metapath_fusion=cfg.metapath_fusion,
            residual=bool(cfg.residual), layer_norm=bool(cfg.layer_norm))
        ckpt_path = E7_ROOT / "original_m4" / "seed_{}".format(seed) / "checkpoint.pt"
        model.load_state_dict(torch.load(str(ckpt_path), map_location="cpu"))
        model.to(DEVICE)
        model.eval()
        logits_list, labels_list, nids_list = [], [], []
        with torch.no_grad():
            for input_nodes, output_nodes, blocks in loader:
                x = blocks[0].srcdata["x"]
                logits_dict = model(blocks, x)
                logits_list.append(logits_dict["review"].detach().cpu().numpy())
                labels_list.append(blocks[-1].dstdata["y"]["review"].detach().cpu().numpy())
                nids_list.append(output_nodes["review"].detach().cpu().numpy())
        logits = np.concatenate(logits_list, axis=0).astype(np.float32)
        y = np.concatenate(labels_list, axis=0).astype(np.int64)
        nids = np.concatenate(nids_list, axis=0).astype(np.int64)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = (probs / probs.sum(axis=1, keepdims=True)).astype(np.float32)
        order = np.argsort(nids)
        if not np.array_equal(nids[order], np.arange(380)) or not np.array_equal(y[order], manifest.expert_label.to_numpy()):
            raise ValueError("seed {} external node order or labels mismatch".format(seed))
        logits, probs, y = logits[order], probs[order], y[order]
        all_logits.append(logits)
        all_probs.append(probs)
        all_nids.append(np.arange(380, dtype=np.int64))
        all_labels.append(y)
        row = {"seed": seed, "checkpoint_sha256": sha256_file(str(ckpt_path)), "n_reviews": 380,
               "seconds": round(time.time() - ts, 2), "prob_fake_min": float(probs[:, 1].min()),
               "prob_fake_max": float(probs[:, 1].max()), "predicted_positive": int((probs[:, 1] >= 0.5).sum())}
        seed_rows.append(row)
        print("M4_EXTERNAL_SEED_DONE", json.dumps(row), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    out_npz = results_dir / "E7_external_m4_predictions.npz"
    np.savez_compressed(str(out_npz), node_id=all_nids[0], labels=all_labels[0],
                        logits=np.stack(all_logits, axis=0), prob=np.stack(all_probs, axis=0),
                        seeds=np.arange(10, dtype=np.int64), threshold=np.float32(0.5))
    audit = {
        "created_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "all_passed": True, "n_papers": 100, "n_reviews": 380,
        "in_dim_dict": in_dim_dict, "out_dim": out_dim,
        "g_meta_nodes": int(sum(g_meta.num_nodes(t) for t in g_meta.ntypes)),
        "g_meta_edges": int(sum(g_meta.num_edges(e) for e in g_meta.canonical_etypes)),
        "n_metapaths": int(sum(len(v) for v in selected_metapaths.values())),
        "threshold": 0.5, "score": "prob[:,1] (fake_score)", "model": "M4 original frozen checkpoints seeds 0-9",
        "external_graph_sha256": sha256_file(str(Path(args.external_prefix) / "reviewcritique" / "graph.bin")),
        "external_features_sha256": sha256_file(args.external_feat),
        "prediction_npz_sha256": sha256_file(str(out_npz)),
        "seeds": seed_rows, "elapsed_seconds": round(time.time() - t0, 2),
    }
    audit_path = results_dir / "E7_m4_external_inference_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E7_M4_EXTERNAL_INFERENCE_DONE", json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
