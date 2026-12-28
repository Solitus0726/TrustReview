"""闸门 1：机制与管线（不训练）。

按 小样本实验方案.md §3 的五条：
  1. 向后兼容：实例权重全 1 时，新代码路径与旧代码路径逐元素一致（容差 1e-6）
  2. 权重生效：改一条评审的权重，目标节点表示必须变化，且不是等比例缩放
  3. 权重非均匀：真实图上统计 metapath_g 的实例权重方差与每类模板的分布
  4. 二部图奇偶检查：终点为 review 的模板起点随长度奇偶翻转，max_mp_length 必须是偶数
  5. 前置代码：build_merged_graph.py 产出的两类节点图可用（规模与划分与方案一致）

旧路径直接从归档目录 `初次投稿/unpacked/Experiments/MECCH_rebuttal/model/MECCH.py` 载入，
比的是"改动前的原始实现"，不是自己手写的等价式。

用法（工作目录为本目录）：
  python gate1_checks.py --dataset small400 --scores data/small400/scores_A_tau1.npz --out_dir ../results
"""

import argparse
import importlib.util
import json
import os
import sys
import types
from datetime import datetime

import dgl
import torch as th
from pathlib import Path

import utils as U
from model.MECCH import MetapathContextEncoder
from utils import get_all_metapaths, metapath_dict2list, get_metapath_g, select_metapaths

LEGACY_DEFAULT = r"/workspace/trustreview\初次投稿\unpacked\Experiments\MECCH_rebuttal"
TOL = 1e-6
REL_TOL = 1e-3

RESULTS = []


def record(check, item, passed, detail):
    RESULTS.append({"check": check, "item": item, "passed": bool(passed), "detail": detail})
    print("[{}] {} | {} | {}".format("PASS" if passed else "FAIL", check, item, detail))


def load_legacy_encoder(legacy_dir):
    path = os.path.join(legacy_dir, "model", "MECCH.py")
    if not os.path.isfile(path):
        raise FileNotFoundError("找不到原目录的 model/MECCH.py: {}".format(path))
    spec = importlib.util.spec_from_file_location("legacy_mecch", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["legacy_mecch"] = mod
    spec.loader.exec_module(mod)
    return mod.MetapathContextEncoder, path


def load_graph(dataset):
    # 走真实加载器：它负责 feat -> x、掩码 -> nid 字典；直接 dgl.load_graphs 拿不到 "x" 字段，
    # 而 DGL 对缺失字段返回空字典不报错，会让后面的 srcdata["x"] 变成莫名的 KeyError
    g, in_dim_dict, out_dim, train_nid_dict, val_nid_dict, test_nid_dict = \
        U._load_review_node_classification_data(Path("data") / dataset, edge_weight="ones")
    meta = {}
    meta_path = os.path.join("data", dataset, "meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    return g, meta, in_dim_dict, train_nid_dict


def set_encoder_inputs(block):
    # 与 MECCHLayer.forward 一致：把源/目标节点表示写成 h_src / h_dst
    for ntype in block.srctypes:
        if block.num_src_nodes(ntype) > 0:
            x = block.srcdata["x"][ntype].float()
            block.srcnodes[ntype].data["h_src"] = x
            block.dstnodes[ntype].data["h_dst"] = x[:block.num_dst_nodes(ntype)]


def first_block(g, ntype, nids, n_layers, batch_size=16):
    sampler = dgl.dataloading.MultiLayerFullNeighborSampler(n_layers)
    loader = dgl.dataloading.NodeDataLoader(g, {ntype: nids}, sampler, batch_size=batch_size, shuffle=False,
                                            drop_last=False, num_workers=0)
    for input_nodes, output_nodes, blocks in loader:
        return blocks[0]
    raise RuntimeError("没有取到 batch")


def long_metapaths(g, max_mp_length):
    all_dict = get_all_metapaths(g, max_length=max_mp_length)
    mp_list = metapath_dict2list(all_dict)
    return [mp for mp in mp_list if len(mp) == max_mp_length]


def check_backward_compat(g, train_nids, legacy_cls, legacy_path, max_mp_length, n_layers, n_heads):
    mp_g, selected = get_metapath_g(g, types.SimpleNamespace(max_mp_length=max_mp_length))
    review_mps = selected.get("review", [])
    if not review_mps:
        record("1 向后兼容", "终点为 review 的模板存在", False, "selected_metapaths 里没有 review 终点模板")
        return None
    mp_str = review_mps[0]
    block = first_block(mp_g, "review", train_nids, n_layers)
    in_dim = block.srcdata["x"]["review"].shape[1]

    legacy = legacy_cls(in_dim, "mean", False, n_heads).eval()
    new = MetapathContextEncoder(in_dim, "mean", False, n_heads).eval()

    w_all = mp_g.edges[mp_str].data["w"]
    record("1 向后兼容", "该模板的实例权重全为 1（旧口径的等价前提）",
           bool(th.allclose(w_all, th.ones_like(w_all))),
           "模板 `{}`，实例 {} 条，权重 min {:.6f} max {:.6f}".format(mp_str, w_all.shape[0],
                                                                     float(w_all.min()), float(w_all.max())))
    with th.no_grad():
        set_encoder_inputs(block)
        out_legacy = legacy(block, None, mp_str)
        set_encoder_inputs(block)
        out_new = new(block, None, mp_str)
    diff = (out_legacy - out_new).abs().max().item()
    scale = max(out_legacy.abs().max().item(), 1e-12)
    record("1 向后兼容", "全 1 权重下新旧路径逐元素一致", diff <= TOL,
           "max|Δ| = {:.3e}（阈值 {:.0e}），相对 {:.3e}；旧实现 {}".format(diff, TOL, diff / scale, legacy_path))
    return diff


def synthetic_two_review_graph(in_dim=8, seed=0):
    g = dgl.heterograph(
        {("paper", "has", "review"): ([0, 0], [0, 1]), ("review", "about", "paper"): ([0, 1], [0, 0])},
        num_nodes_dict={"paper": 1, "review": 2})
    th.manual_seed(seed)
    g.nodes["paper"].data["x"] = th.randn(1, in_dim)
    g.nodes["review"].data["x"] = th.randn(2, in_dim)
    g.nodes["review"].data["y"] = th.tensor([0, 1])
    g.edges[("paper", "has", "review")].data["w"] = th.ones(2)
    return g


def check_weight_effect(max_mp_length, n_heads, n_layers, in_dim=8):
    enc = MetapathContextEncoder(in_dim, "mean", False, n_heads).eval()

    def forward_with(w_vec):
        g = synthetic_two_review_graph(in_dim=in_dim)
        g.edges[("review", "about", "paper")].data["w"] = th.tensor(w_vec, dtype=th.float32)
        mp_g, selected = get_metapath_g(g, types.SimpleNamespace(max_mp_length=max_mp_length))
        mp_str = selected["review"][0]
        block = first_block(mp_g, "review", th.arange(2), n_layers, batch_size=2)
        with th.no_grad():
            set_encoder_inputs(block)
            out = enc(block, None, mp_str)
        return out.detach().clone(), mp_str

    out_a, mp_str = forward_with([0.9, 0.1])
    out_b, _ = forward_with([0.3, 0.1])
    delta = (out_b - out_a).abs().max().item()
    rel = delta / max(out_a.abs().max().item(), 1e-12)
    record("2 权重生效", "改一条评审的权重后目标表示变化", rel > REL_TOL,
           "模板 `{}`；最大相对变化 {:.3e}（阈值 {:.0e}）".format(mp_str, rel, REL_TOL))

    ratio = (out_b.abs() + 1e-12) / (out_a.abs() + 1e-12)
    spread = (ratio.max() - ratio.min()).item()
    record("2 权重生效", "变化不是等比例缩放", spread > REL_TOL,
           "逐维缩放比的极差 {:.3e}（等比例缩放时该值应为 0）".format(spread))
    return rel, spread


def template_weight_stats(mp_g, max_mp_length):
    stats = []
    for etype in mp_g.canonical_etypes:
        if "w" not in mp_g.edges[etype].data.keys():
            continue
        w = mp_g.edges[etype].data["w"].float()
        if w.shape[0] == 0:
            continue
        stats.append({
            "etype": str(etype), "src": etype[0], "dst": etype[2], "mp": etype[1],
            "n_instances": int(w.shape[0]),
            "w_mean": float(w.mean()), "w_std": float(w.std()),
            "w_min": float(w.min()), "w_max": float(w.max()),
            "frac_eq_1": float((w == 1).float().mean()),
        })
    return stats


def check_weight_nonuniform(g, scores_path, max_mp_length):
    g_w = U._apply_edge_weight(g, scores_path)
    mp_g, selected = get_metapath_g(g_w, types.SimpleNamespace(max_mp_length=max_mp_length))
    stats = template_weight_stats(mp_g, max_mp_length)
    # 模型实际用的是 select_metapaths 选出的 max-length 模板；这里按 (起点, 终点, 跳数) 精确挑，
    # 不能只按终点筛，否则会拿 2 跳的 paper->review 模板（按规则权重恒为 1）当断言对象
    used = [s for s in stats if s["src"] == "review" and s["dst"] == "review"
            and s["mp"].count("=>") == 2 * max_mp_length]
    if not used:
        record("3 权重非均匀", "模型使用的 review 终点模板存在", False, "没找到起点 review、{} 跳、终点 review 的模板".format(
            max_mp_length))
        return stats, None
    worst = used[0]
    record("3 权重非均匀", "模型使用的模板实例权重方差大于 0", worst["w_std"] > 1e-6,
           "`{}` 实例 {} 条，std {:.6f}，非 1 比例 {:.3f}".format(worst["mp"], worst["n_instances"],
                                                                worst["w_std"], 1 - worst["frac_eq_1"]))
    paper_src = [s for s in stats if s["src"] == "paper" and s["n_instances"] > 0]
    if paper_src:
        record("3 权重非均匀", "起点为论文的模板权重恒为 1（按规则取 1）",
               all(abs(s["frac_eq_1"] - 1.0) < 1e-9 for s in paper_src),
               "；".join("`{}` n={} frac_eq_1={:.3f}".format(s["mp"], s["n_instances"], s["frac_eq_1"])
                         for s in paper_src))
    return stats, worst


def check_parity(g, max_mp_length):
    all_dict = get_all_metapaths(g, max_length=max_mp_length)
    mp_list = metapath_dict2list(all_dict)
    detail = {}
    for ln in range(1, max_mp_length + 1):
        detail["len{}".format(ln)] = {dst: mps for dst, mps in select_metapaths(mp_list, length=ln).items()}
    # 起点/终点直接取元路径元组，不从字符串解析（mp:review=>about=>... 里第二段是边类型，不是节点类型）
    long_mps = [mp for mp in mp_list if len(mp) == max_mp_length]
    review_long = [mp for mp in long_mps if mp[-1][-1] == "review"]
    starts = sorted(set(mp[0][0] for mp in review_long))
    record("4 奇偶检查", "max_mp_length 为偶数", max_mp_length % 2 == 0, "max_mp_length = {}".format(max_mp_length))
    record("4 奇偶检查", "终点为 review 的 {} 跳模板起点是 review".format(max_mp_length), starts == ["review"],
           "模板 {} 条，起点集合 {}".format(len(review_long), starts))
    if max_mp_length >= 3:
        odd = [mp for mp in mp_list if len(mp) == 3 and mp[-1][-1] == "review"]
        odd_starts = sorted(set(mp[0][0] for mp in odd))
        record("4 奇偶检查", "长度 3 的 review 终点模板起点是 paper（奇数长度会静默退化成全 1，故不采用）",
               odd_starts == ["paper"],
               "长度 3 的 review 终点模板 {} 条，起点集合 {}".format(len(odd), odd_starts))
    return detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="small400")
    ap.add_argument("--scores", default=os.path.join("data", "small400", "scores_A_tau1.npz"))
    ap.add_argument("--legacy_dir", default=LEGACY_DEFAULT)
    ap.add_argument("--max_mp_length", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--out_dir", default="../results")
    args = ap.parse_args()

    th.set_num_threads(4)
    g, meta, in_dim_dict, train_nid_dict = load_graph(args.dataset)
    record("5 前置代码", "两类节点图存在且规模与方案一致",
           bool(meta) and meta.get("num_papers") == 400 and meta.get("num_reviews") == 2171,
           "papers={} reviews={} split={} 特征 {} 维（fit={}）".format(
               meta.get("num_papers"), meta.get("num_reviews"), meta.get("split"),
               meta.get("feature", {}).get("dim"), meta.get("feature", {}).get("fit_scope")))
    record("5 前置代码", "划分与方案一致（280/60/60 篇，1542/313/316 行）",
           meta.get("split_sizes", {}).get("train_rows") == 1542
           and meta.get("split_sizes", {}).get("val_rows") == 313
           and meta.get("split_sizes", {}).get("test_rows") == 316,
           json.dumps(meta.get("split_sizes", {}), ensure_ascii=False))
    record("5 前置代码", "build_merged_graph.py 与 edge_weight.py 就位",
           os.path.isfile("build_merged_graph.py") and os.path.isfile("edge_weight.py"),
           "build_merged_graph.py / edge_weight.py")

    legacy_cls, legacy_path = load_legacy_encoder(args.legacy_dir)
    diff = check_backward_compat(g, train_nid_dict["review"], legacy_cls, legacy_path, args.max_mp_length,
                                 args.n_layers, args.n_heads)
    rel, spread = check_weight_effect(args.max_mp_length, args.n_heads, args.n_layers)
    stats, worst = check_weight_nonuniform(g, args.scores, args.max_mp_length)
    parity = check_parity(g, args.max_mp_length)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": args.dataset, "scores": os.path.abspath(args.scores), "legacy_code": legacy_path,
        "max_mp_length": args.max_mp_length, "tolerance": {"abs": TOL, "rel": REL_TOL},
        "backward_compat_max_abs_diff": diff, "weight_effect_rel_change": rel,
        "weight_effect_scale_spread": spread, "template_weight_stats": stats, "parity": parity,
        "n_pass": sum(1 for r in RESULTS if r["passed"]), "n_total": len(RESULTS), "results": RESULTS,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "gate1-report.json")
    with open(json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    md = ["# 闸门 1 报告（机制与管线）", "",
          "生成时间 {}；数据集 `{}`；权重缓存 `{}`；旧实现 `{}`。".format(
              summary["created_at"], args.dataset, os.path.relpath(summary["scores"]), legacy_path), "",
          "通过 {}/{} 条。".format(summary["n_pass"], summary["n_total"]), "",
          "| 检查 | 项 | 结果 | 详情 |", "|---|---|---|---|"]
    for r in RESULTS:
        md.append("| {} | {} | {} | {} |".format(r["check"], r["item"], "通过" if r["passed"] else "未通过",
                                                 r["detail"]))
    md += ["", "## 每类模板的实例数与权重分布（真实权重：" + os.path.basename(args.scores) + "）", "",
           "| 模板 | 起点 | 终点 | 实例数 | 权重均值 | 标准差 | 最小 | 最大 | 等于 1 的比例 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s in stats:
        md.append("| `{}` | {} | {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.3f} |".format(
            s["mp"], s["src"], s["dst"], s["n_instances"], s["w_mean"], s["w_std"], s["w_min"], s["w_max"],
            s["frac_eq_1"]))
    md_path = os.path.join(args.out_dir, "gate1-report.md")
    with open(md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")

    print("报告: {} / {}".format(os.path.abspath(json_path), os.path.abspath(md_path)))
    failed = [r for r in RESULTS if not r["passed"]]
    print("闸门 1 通过 {}/{}".format(summary["n_pass"], summary["n_total"]))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
