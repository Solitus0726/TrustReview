import argparse
from pathlib import Path

import dgl
import torch as th
import torch.nn.functional as F

from model.MECCH import MECCH, khopMECCH
from utils import get_metapath_g, get_khop_g, load_base_config, load_model_config


def _prepare_review_graph(g, no_text=False):
    # Match utils.load_data_nc() behavior for review-style datasets.
    x = g.ndata.pop("feat")
    y_review = g.nodes["review"].data.get("label")
    train_mask = g.nodes["review"].data.get("train_mask")
    val_mask = g.nodes["review"].data.get("val_mask")
    test_mask = g.nodes["review"].data.get("test_mask")

    g = g.long()
    g.nodes["paper"].data["x"] = (th.zeros_like(x["paper"]) if no_text else x["paper"]).float()
    g.nodes["review"].data["x"] = (th.zeros_like(x["review"]) if no_text else x["review"]).float()
    g.nodes["reviewer"].data["x"] = (th.zeros_like(x["reviewer"]) if no_text else x["reviewer"]).float()

    if y_review is not None:
        g.nodes["review"].data["y"] = y_review.long()

    in_dim_dict = {
        "paper": g.nodes["paper"].data["x"].shape[1],
        "review": g.nodes["review"].data["x"].shape[1],
        "reviewer": g.nodes["reviewer"].data["x"].shape[1],
    }
    if y_review is None:
        raise ValueError("No label found on review nodes.")
    out_dim = int(g.nodes["review"].data["y"].max().item() + 1)

    train_nid_dict = {"review": train_mask.nonzero().flatten().long()} if train_mask is not None else {}
    val_nid_dict = {"review": val_mask.nonzero().flatten().long()} if val_mask is not None else {}
    test_nid_dict = {"review": test_mask.nonzero().flatten().long()} if test_mask is not None else {}

    return g, in_dim_dict, out_dim, train_nid_dict, val_nid_dict, test_nid_dict


def build_model(g, in_dim_dict, out_dim, args):
    if args.model != "MECCH":
        raise NotImplementedError("predict_review.py currently supports model=MECCH only")

    if args.ablation:
        g = get_khop_g(g, args)
        model = khopMECCH(
            g,
            in_dim_dict,
            args.hidden_dim,
            out_dim,
            args.n_layers,
            dropout=args.dropout,
            residual=args.residual,
            layer_norm=args.layer_norm,
        )
    else:
        g, selected_metapaths = get_metapath_g(g, args)
        n_heads_list = [args.n_heads] * args.n_layers
        model = MECCH(
            g,
            selected_metapaths,
            in_dim_dict,
            args.hidden_dim,
            out_dim,
            args.n_layers,
            n_heads_list,
            dropout=args.dropout,
            context_encoder=args.context_encoder,
            use_v=args.use_v,
            metapath_fusion=args.metapath_fusion,
            residual=args.residual,
            layer_norm=args.layer_norm,
        )
    return g, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", type=str, help="defaults to data/<dataset>/graph.bin")
    ap.add_argument("--save", type=str, required=True, help="save dir containing checkpoint.pt and config jsons")
    ap.add_argument("--review_id", type=int, nargs="+", required=True, help="review node id(s)")
    ap.add_argument("--gpu", "-g", type=int, default=-1)
    ap.add_argument("--dataset", "-d", type=str, default="myreviews")
    ap.add_argument("--model", "-m", type=str, default="MECCH")
    ap.add_argument("--context_encoder", type=str, choices=["mean", "attention"])
    ap.add_argument("--no_text", action="store_true")
    ap.add_argument("--list_test_ids", action="store_true", help="list all test review ids and exit")
    ap.add_argument("--label", type=int, choices=[0, 1], help="filter test ids by label when listing")
    ap.add_argument("--limit", type=int, default=0, help="limit number of ids to print when listing")

    args = ap.parse_args()

    save_dir = Path(args.save)
    base_cfg = load_base_config(str(save_dir / "base.json"))
    model_cfg = load_model_config(str(save_dir / f"{args.model}.json"), args.dataset)
    cfg = {}
    cfg.update(base_cfg)
    cfg.update(model_cfg)
    cfg.update(vars(args))
    if cfg.get("context_encoder") is None:
        cfg["context_encoder"] = model_cfg.get("context_encoder", "mean")
    args = argparse.Namespace(**cfg)
    if not hasattr(args, "max_mp_length"):
        args.max_mp_length = 4

    # load graph
    if args.graph is None:
        args.graph = str(Path("data") / args.dataset / "graph.bin")

    glist, _ = dgl.load_graphs(args.graph)
    g_raw = glist[0]
    g, in_dim_dict, out_dim, _, _, _ = _prepare_review_graph(g_raw, no_text=args.no_text)
    # device
    use_cuda = args.gpu >= 0 and th.cuda.is_available()
    args.device = th.device("cuda", args.gpu) if use_cuda else th.device("cpu")

    # list test ids if requested (no model/ckpt needed)
    if args.list_test_ids:
        test_mask = g.nodes["review"].data.get("test_mask")
        if test_mask is None:
            print("No test_mask found on review nodes.")
            return
        test_ids = th.nonzero(test_mask, as_tuple=False).flatten().cpu().tolist()
        if args.label is not None:
            y = g.nodes["review"].data.get("label")
            if y is None:
                y = g.nodes["review"].data.get("y")
            if y is None:
                print("No label found on review nodes.")
                return
            test_ids = [rid for rid in test_ids if int(y[rid].item()) == args.label]
        if args.limit and args.limit > 0:
            test_ids = test_ids[:args.limit]
        label_info = f" label={args.label}" if args.label is not None else ""
        print(f"test_review_ids{label_info}:", test_ids)
        return

    # build model
    g, model = build_model(g, in_dim_dict, out_dim, args)
    ckpt_path = save_dir / "checkpoint.pt"
    model.load_state_dict(th.load(str(ckpt_path), map_location=args.device))
    model.to(args.device)
    model.eval()
    g = g.to(args.device)

    # predict
    target_ntype = "review"
    review_ids = th.tensor(args.review_id, dtype=th.int64, device=args.device)
    nid_dict = {target_ntype: review_ids}
    if args.n_neighbor_samples <= 0:
        sampler = dgl.dataloading.MultiLayerFullNeighborSampler(args.n_layers)
    else:
        sampler = dgl.dataloading.MultiLayerNeighborSampler(
            [{etype: args.n_neighbor_samples for etype in g.canonical_etypes}] * args.n_layers
        )
    dataloader = dgl.dataloading.NodeDataLoader(
        g,
        nid_dict,
        sampler,
        batch_size=len(args.review_id),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        device=args.device,
    )

    with th.no_grad():
        for _, output_nodes, blocks in dataloader:
            input_features = blocks[0].srcdata["x"]
            logits_dict = model(blocks, input_features)
            logits = logits_dict[target_ntype]
            probs = F.softmax(logits, dim=-1)

            out_ids = output_nodes[target_ntype].cpu().tolist()
            probs = probs.cpu().tolist()
            labels = g.nodes[target_ntype].data["y"][output_nodes[target_ntype]].cpu().tolist()
            train_mask = g.nodes[target_ntype].data.get("train_mask")
            val_mask = g.nodes[target_ntype].data.get("val_mask")
            test_mask = g.nodes[target_ntype].data.get("test_mask")

            for rid, p, y in zip(out_ids, probs, labels):
                pred = int(max(range(len(p)), key=lambda i: p[i]))
                split = "unknown"
                if train_mask is not None and train_mask[rid]:
                    split = "train"
                elif val_mask is not None and val_mask[rid]:
                    split = "val"
                elif test_mask is not None and test_mask[rid]:
                    split = "test"
                print(
                    f"review_id={rid} split={split} label={y} pred={pred} "
                    f"P(real)={p[0]:.4f} P(fake)={p[1]:.4f}"
                )


if __name__ == "__main__":
    main()
