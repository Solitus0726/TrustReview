# T4.4/T4.5 step two: score one graph with the frozen checkpoint (no retraining).
# Follow the verified path in dump_run_probs.py (load_data_nc injects edge weights and features -> get_metapath_g -> MECCH -> batched forward pass),
# The only difference is that multiple frozen runs can be passed at once, scored one by one, and each saved to its own npz.
# Usage (server, working dir ~/trustreview/proj):
#   python t44_score.py --dataset t44_block_p10 --feat data/arm_weights/t44_block_p10.npz \
#       --cols z,gap_q1,halfsim_q1,gap_q3,halfsim_q3 \
#       --runs saves/MECCH/all_2type_paper/15,saves/MECCH/all_2type_paper/16 \
#       --out_dir ~/trustreview/results/t44_probs --tag block_p10

import argparse
import json
import os
import types
from pathlib import Path

import dgl
import numpy as np
import torch as th

import utils as U
from model.MECCH import MECCH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--feat", default="none")
    ap.add_argument("--cols", default="")
    ap.add_argument("--runs", required=True, help="Comma-separated frozen run directories (score each one's checkpoint once)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch_size", type=int, default=4096)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = U.load_data_nc(
        args.dataset, no_text=False, no_ewrite=False, no_eabout=False, no_ereview=False,
        edge_weight="ones", edge_feature=args.feat, edge_feature_cols=args.cols)
    print('Figure %s: review input dimension %d' % (args.dataset, in_dim_dict["review"]), flush=True)
    y = g.nodes["review"].data["y"].cpu().numpy().astype(np.int64)
    row_id = g.nodes["review"].data["row_id"].cpu().numpy().astype(np.int64)
    n_all = len(y)
    # Also store masks for all three sides: this lets each frozen run use its own threshold selected on the validation set (required by the T4.4 definition)
    masks = {}
    for split, nid_dict in (("train", train_nid), ("val", val_nid), ("test", test_nid)):
        m = np.zeros(n_all, dtype=bool)
        m[nid_dict["review"].cpu().numpy().astype(np.int64)] = True
        masks[split] = m

    for run_dir in [x.strip() for x in args.runs.split(",") if x.strip()]:
        run_args = json.loads((Path(run_dir) / "run_args.json").read_text(encoding="utf-8"))
        cfg = json.load(open("configs/base.json"))
        cfg.update(json.load(open("configs/MECCH.json"))["default"])
        cfg.update({k: v for k, v in run_args.items() if k in cfg})
        cfg["max_mp_length"] = int(run_args.get("max_mp_length", 4))
        a = types.SimpleNamespace(**cfg)
        mp_g, selected = U.get_metapath_g(g, a)
        model = MECCH(mp_g, selected, in_dim_dict, a.hidden_dim, out_dim, a.n_layers,
                      [a.n_heads] * a.n_layers, dropout=0.0, context_encoder=a.context_encoder,
                      use_v=a.use_v, metapath_fusion=a.metapath_fusion, residual=a.residual,
                      layer_norm=a.layer_norm)
        ckpt = th.load(str(Path(run_dir) / "checkpoint.pt"), map_location="cpu")
        model.load_state_dict(ckpt if isinstance(ckpt, dict) else ckpt.state_dict(), strict=False)
        device = th.device("cuda" if th.cuda.is_available() else "cpu")
        model = model.to(device).eval()
        mp_g = mp_g.to(device)
        sampler = dgl.dataloading.MultiLayerFullNeighborSampler(a.n_layers)
        loader = dgl.dataloading.NodeDataLoader(mp_g, {"review": th.arange(n_all).to(device)}, sampler,
                                                batch_size=args.batch_size, shuffle=False,
                                                drop_last=False, num_workers=0)
        prob = np.zeros(n_all, dtype=np.float64)
        with th.no_grad():
            for _, _, blocks in loader:
                logits = model(blocks, blocks[0].srcdata["x"])["review"]
                p = th.softmax(logits, dim=-1)[:, 1]
                prob[blocks[-1].dstdata[dgl.NID]["review"].cpu().numpy()] = p.cpu().numpy()
        out = os.path.join(args.out_dir, "%s__%s.npz" % (args.tag, Path(run_dir).name))
        np.savez_compressed(out, prob=prob.astype(np.float32), label=y, row_id=row_id,
                            mask_train=masks["train"], mask_val=masks["val"], mask_test=masks["test"],
                            meta_json=json.dumps({"dataset": args.dataset, "run_dir": run_dir,
                                                  "feat": args.feat, "cols": args.cols}, ensure_ascii=False))
        print('  wrote %s (%d nodes)' % (out, n_all), flush=True)


if __name__ == "__main__":
    main()
