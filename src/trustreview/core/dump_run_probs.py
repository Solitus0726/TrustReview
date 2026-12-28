# 把一批 run 的全节点概率从 checkpoint 重算出来（不重训），供"验证集选阈值"那一版表格用。
# 训练时只落了 test_predictions.npz，验证集概率没落盘；阈值必须在验证集上选，所以这里做一次前向。
# 不同臂的评审节点输入维度不同（注入了不同列），因此按"注入文件 + 列组合"分组重建模型。
# 输出：<out_dir>/<arm>_s<seed>.npz（prob 全节点 + train/val/test 掩码 + 标签 + 元信息）
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python dump_run_probs.py --index ~/trustreview/results/p2_run_index.tsv --dataset all_2type_paper \
#       --out_dir ~/trustreview/results/p2_probs

import argparse
import csv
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
    ap.add_argument("--index", required=True)
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--only_arms", default="", help="只跑这些臂（逗号分隔）；默认全部")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    with open(args.index, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r.get("dataset") or "").strip() != args.dataset or (r.get("status") or "") != "done":
                continue
            rows.append(r)
    want = [a.strip() for a in args.only_arms.split(",") if a.strip()]
    if want:
        rows = [r for r in rows if r["arm"] in want]
    print("待重算 %d 个 run" % len(rows), flush=True)

    # 按"注入文件 + 列组合"分组：不同臂的评审节点输入维度不同，必须与训练时同口径重建模型
    groups = {}
    for r in rows:
        ra = json.loads((Path(r["dir"]) / "run_args.json").read_text(encoding="utf-8"))
        ef = ra.get("edge_feature") or "none"
        if ef in ("none", None, ""):
            key = ("none", "")
        else:
            key = (os.path.basename(str(ef)), ra.get("edge_feature_cols") or "z")
        groups.setdefault(key, []).append(r)
    print("按注入口径分成 %d 组：%s" % (len(groups), {str(k): len(v) for k, v in groups.items()}), flush=True)

    for (feat, cols), grp in sorted(groups.items()):
        feat_arg = "none" if feat == "none" else os.path.join("data/arm_weights", feat)
        g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = U._load_review_node_classification_data(
            Path("data") / args.dataset, edge_weight="ones",
            edge_feature=feat_arg, edge_feature_cols=(cols or "z"))
        y = g.nodes["review"].data["y"].cpu().numpy().astype(np.int64)
        n_all = len(y)
        masks = {}
        for split, nid_dict in (("train", train_nid), ("val", val_nid), ("test", test_nid)):
            m = np.zeros(n_all, dtype=bool)
            m[nid_dict["review"].cpu().numpy().astype(np.int64)] = True
            masks[split] = m
        print("== 组 %s / %s：%d 个 run，评审输入维度 %d" % (feat, cols, len(grp), in_dim_dict["review"]),
              flush=True)

        for i, r in enumerate(grp, 1):
            run_dir = r["dir"]
            out_path = os.path.join(args.out_dir, "%s_s%s.npz" % (r["arm"], r["seed"]))
            if os.path.exists(out_path):
                print("[skip] %s 已存在" % out_path, flush=True)
                continue
            run_args = json.loads((Path(run_dir) / "run_args.json").read_text(encoding="utf-8"))
            max_mp = int(run_args.get("max_mp_length", 4))
            cfg = json.load(open("configs/base.json"))
            cfg.update(json.load(open("configs/MECCH.json"))["default"])
            cfg.update({k: v for k, v in run_args.items() if k in cfg})
            cfg["max_mp_length"] = max_mp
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
            np.savez_compressed(out_path, prob=prob.astype(np.float32), label=y,
                                mask_train=masks["train"], mask_val=masks["val"], mask_test=masks["test"],
                                meta_json=json.dumps({"run_dir": run_dir, "arm": r["arm"], "seed": r["seed"],
                                                      "dataset": args.dataset, "edge_feature": feat,
                                                      "cols": cols}, ensure_ascii=False))
            if i % 10 == 0 or i == len(grp):
                print("  %d/%d 完成（最近 %s）" % (i, len(grp), out_path), flush=True)
    print("全部完成", flush=True)


if __name__ == "__main__":
    main()
