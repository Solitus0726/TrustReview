# T5.1 efficiency table (plan §5.6): measure only our own system (baselines are not rerun).
# The two tiers must be reported separately, not mixed:
# * `forward` = forward pass only (model inference, graph already built, features already computed);
# * `offline` = includes offline feature computation (lexical tier -> feature tier -> graph build); the caller's ops script times it separately and merges it into this file.
# Run one column on A100 and one on local CPU: this script switches with `--device`, using the same code, the same graph, and the same checkpoint.
# Usage (server / local, working dir Full Experiments/code):
#   python efficiency_bench.py --dataset all_2type_paper --feat data/arm_weights/feat_all.npz \
#       --cols z,gap_q1,halfsim_q1,gap_q3,halfsim_q3 --run saves/MECCH/all_2type_paper/15 \
#       --device cuda --limit 0 --repeat 3 --out ../results/t51_forward_a100.json

import argparse
import json
import os
import platform
import time
import types
from datetime import datetime
from pathlib import Path

import dgl
import numpy as np
import torch as th

import utils as U
from model.MECCH import MECCH


def build(dataset, feat, cols, run_dir):
    g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = U.load_data_nc(
        dataset, no_text=False, no_ewrite=False, no_eabout=False, no_ereview=False,
        edge_weight="ones", edge_feature=feat, edge_feature_cols=cols)
    with open(os.path.join(run_dir, "run_args.json"), encoding="utf-8") as fh:
        run_args = json.load(fh)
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
    return mp_g, model, a, test_nid["review"], in_dim_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--feat", default="data/arm_weights/feat_all.npz")
    ap.add_argument("--cols", default="z,gap_q1,halfsim_q1,gap_q3,halfsim_q3")
    ap.add_argument("--run", default="saves/MECCH/all_2type_paper/15")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--limit", type=int, default=0, help='Only use the first N test nodes (0=all); both machines must use the same N to be comparable')
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0,
                    help='torch CPU thread count (0=use default). The CPU column must explicitly align the thread count, otherwise the two machines are not comparable')
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.threads > 0:
        th.set_num_threads(args.threads)

    t_load = time.time()
    mp_g, model, a, test_nodes, in_dim_dict = build(args.dataset, args.feat, args.cols, args.run)
    load_s = time.time() - t_load

    device = th.device(args.device if (args.device == "cpu" or th.cuda.is_available()) else "cpu")
    note_dev = args.device if device.type == "cuda" else "cpu"
    model = model.to(device).eval()
    mp_g = mp_g.to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_params_train = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    if args.limit and args.limit < len(test_nodes):
        sel = test_nodes[:args.limit]
    else:
        sel = test_nodes
    print('device=%s | test nodes %d (using %d this time) | parameter count %d | graph build + load %.1f seconds'
          % (note_dev, len(test_nodes), len(sel), n_params, load_s))

    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(a.n_layers)
    loader = dgl.dataloading.NodeDataLoader(mp_g, {"review": sel.to(device)}, sampler,
                                            batch_size=args.batch_size, shuffle=False,
                                            drop_last=False, num_workers=0)

    def one_pass():
        with th.no_grad():
            for _, _, blocks in loader:
                _ = model(blocks, blocks[0].srcdata["x"])["review"]

    for _ in range(args.warmup):
        one_pass()
    if device.type == "cuda":
        th.cuda.synchronize()
        th.cuda.reset_peak_memory_stats()

    times = []
    for _ in range(args.repeat):
        if device.type == "cuda":
            th.cuda.synchronize()
        t0 = time.time()
        one_pass()
        if device.type == "cuda":
            th.cuda.synchronize()
        times.append(time.time() - t0)
    n = int(len(sel))
    med = float(np.median(times))
    out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": args.dataset, "run": args.run, "device": note_dev,
        "host": platform.node(), "cpu": platform.processor() or platform.machine(),
        "torch": th.__version__, "dgl": dgl.__version__,
        "os_cpu_count": os.cpu_count(), "torch_num_threads": th.get_num_threads(),
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads_env": os.environ.get("MKL_NUM_THREADS"),
        "n_target_nodes": n, "n_test_nodes_total": int(len(test_nodes)),
        "batch_size": args.batch_size, "repeat": args.repeat, "warmup": args.warmup,
        "params_total": n_params, "params_trainable": n_params_train,
        "in_dim_review": int(in_dim_dict["review"]),
        "graph_build_and_load_seconds": round(load_s, 3),
        "forward_seconds_per_pass": [round(x, 4) for x in times],
        "forward_seconds_median": round(med, 4),
        "ms_per_sample_median": round(1000.0 * med / n, 4),
        "throughput_samples_per_second": round(n / med, 2),
        "peak_memory": None,
        "note": ('Forward only (model inference): the graph is already built and the consistency features are already computed.'
                 'Batch prerequisite — `z` needs other reviews of the same paper, so it cannot be computed when a single item arrives,'
                 'So deployment must bring in the entire submission for batch processing.'),
    }
    if device.type == "cuda":
        out["peak_memory"] = {
            "allocated_bytes": int(th.cuda.max_memory_allocated()),
            "reserved_bytes": int(th.cuda.max_memory_reserved()),
            "allocated_mb": round(th.cuda.max_memory_allocated() / 1048576.0, 2),
            "reserved_mb": round(th.cuda.max_memory_reserved() / 1048576.0, 2),
            "device_name": th.cuda.get_device_name(0)}

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print('  median %.4f seconds/round | %.3f ms/sample | %.1f samples/second%s'
          % (med, out["ms_per_sample_median"], out["throughput_samples_per_second"],
             (' | peak GPU memory %.1f MB (allocated) / %.1f MB (reserved)'
              % (out["peak_memory"]["allocated_mb"], out["peak_memory"]["reserved_mb"])) if out["peak_memory"] else ""))
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
