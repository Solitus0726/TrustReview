# Evaluate a run archive on the train/val/test masks: distinguishes "never fit the training set" from "overfit but does not generalize".
# Output also includes the predicted positive-class ratio on each split, to check for degeneration into a constant predictor.
# Usage (server, working dir ~/trustreview/proj):
#   python eval_run_masks.py --dataset probeX1_Fgraph_Gmask --run_dir saves/MECCH/probeX1_Fgraph_Gmask/1

import argparse
import json
import types
from pathlib import Path

import dgl
import numpy as np
import torch as th
from sklearn.metrics import roc_auc_score

import utils as U
from model.MECCH import MECCH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--out", default=None)
    cli = ap.parse_args()

    run_args = json.loads((Path(cli.run_dir) / "run_args.json").read_text(encoding="utf-8"))
    max_mp = int(run_args.get("max_mp_length", 4))
    cfg = json.load(open("configs/base.json"))
    cfg.update(json.load(open("configs/MECCH.json"))["default"])
    cfg.update({k: v for k, v in run_args.items() if k in cfg})
    cfg["max_mp_length"] = max_mp
    args = types.SimpleNamespace(**cfg)

    g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = U._load_review_node_classification_data(
        Path("data") / cli.dataset, edge_weight="ones")
    mp_g, selected = U.get_metapath_g(g, args)
    n_heads_list = [args.n_heads] * args.n_layers
    model = MECCH(mp_g, selected, in_dim_dict, args.hidden_dim, out_dim, args.n_layers, n_heads_list,
                  dropout=0.0, context_encoder=args.context_encoder, use_v=args.use_v,
                  metapath_fusion=args.metapath_fusion, residual=args.residual, layer_norm=args.layer_norm)
    ckpt = th.load(str(Path(cli.run_dir) / "checkpoint.pt"), map_location="cpu")
    state = ckpt if isinstance(ckpt, dict) else ckpt.state_dict()
    missing, unexpected = model.load_state_dict(state, strict=False)
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    mp_g = mp_g.to(device)

    n_all = mp_g.num_nodes("review")
    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(args.n_layers)
    loader = dgl.dataloading.NodeDataLoader(mp_g, {"review": th.arange(n_all).to(device)}, sampler,
                                            batch_size=cli.batch_size, shuffle=False, drop_last=False, num_workers=0)
    prob1 = np.zeros(n_all, dtype=np.float64)
    with th.no_grad():
        for _, _, blocks in loader:
            logits = model(blocks, blocks[0].srcdata["x"])["review"]
            p = th.softmax(logits, dim=-1)[:, 1]
            prob1[blocks[-1].dstdata[dgl.NID]["review"].cpu().numpy()] = p.cpu().numpy()

    # The loader renames label to y and pops the three masks, returning only the nid dict, so rebuild them here from y and nid
    y = g.nodes["review"].data["y"].cpu().numpy().astype(np.int64)
    n_all_g = len(y)
    masks = {"train": np.zeros(n_all_g, dtype=bool), "val": np.zeros(n_all_g, dtype=bool),
             "test": np.zeros(n_all_g, dtype=bool)}
    for split, nid_dict in (("train", train_nid), ("val", val_nid), ("test", test_nid)):
        masks[split][nid_dict["review"].cpu().numpy().astype(np.int64)] = True

    out = {"dataset": cli.dataset, "run_dir": cli.run_dir, "max_mp_length": max_mp,
           "load_state_dict": {"missing": list(missing), "unexpected": list(unexpected)}, "splits": {}}
    for split in ("train", "val", "test"):
        m = masks[split]
        p, yy = prob1[m], y[m]
        pred = (p > 0.5).astype(np.int64)
        row = {"n": int(m.sum()), "true_pos": int(yy.sum()), "pred_pos": int(pred.sum()),
               "acc": float((pred == yy).mean()),
               "majority_baseline": float(max(yy.mean(), 1 - yy.mean())),
               "prob_unique": int(len(np.unique(np.round(p, 6)))), "prob_std": float(p.std()),
               "auroc_pos_fake": float(roc_auc_score(yy, p))}
        row["auroc_pos_real"] = float(1.0 - row["auroc_pos_fake"])
        out["splits"][split] = row
    line = json.dumps(out, ensure_ascii=False)
    if cli.out:
        with open(cli.out, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
