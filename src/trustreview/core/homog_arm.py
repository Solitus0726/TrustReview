# Group C isomorphic baselines (GCN / GAT): map the paper/review node types into the same space, remove type-specific aggregation and metapaths,
# Run plain GCN / GAT on the bipartite graph. Other budgets match the graph arm (max 500 epochs, patience 50, early stopping criterion
# (val_macro_f1+val_micro_f1)/2, Adam lr 0.005 / wd 0.001, dropout 0.5, same set of seeds).
# Note (to include in the report): the homogeneous model has no metapaths or neighbor sampling and covers the whole graph in one forward pass, so it is trained full-batch
# (16.6k nodes, very little GPU memory); this is an inherent difference of this cell, not a reduced budget.
# The only difference is the aggregation method: GCN uses dgl.nn.GraphConv (symmetric normalization), GAT uses dgl.nn.GATConv (4 heads × 16 dims).
# Usage (server, working dir ~/trustreview/proj):
#   python homog_arm.py --dataset all_2type_paper --gpu 1 --seed 0 --arch GCN

import argparse
import json
import random
import time
from pathlib import Path

import dgl
import numpy as np
import torch as th
import torch.nn.functional as F

import utils as U
import experiment.utils as EU


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)


class HomogNet(th.nn.Module):
    def __init__(self, in_dim, hidden=64, n_layers=2, n_class=2, dropout=0.5, arch="GCN", n_heads=4,
                 residual=True):
        super().__init__()
        # Both node types have the same feature dimension (the same 5000-dim TF-IDF space) and share one input projection = mapped to the same space
        self.proj = th.nn.Linear(in_dim, hidden)
        self.convs = th.nn.ModuleList()
        for _ in range(n_layers):
            if arch == "GCN":
                self.convs.append(dgl.nn.GraphConv(hidden, hidden, allow_zero_in_degree=True))
            else:
                assert hidden % n_heads == 0
                self.convs.append(dgl.nn.GATConv(hidden, hidden // n_heads, num_heads=n_heads,
                                                 allow_zero_in_degree=True))
        self.dropout = th.nn.Dropout(dropout)
        self.head = th.nn.Linear(hidden, n_class)
        # Same rule as the main config: residual skip connection (main case --residual true). Without residuals, both the two-layer heterogeneous and homogeneous aggregation degenerate into a constant predictor,
        # This was already hit in the probe that merges the two graph types; it is on by default here.
        self.residual = residual

    def forward(self, g, x):
        h = self.dropout(F.relu(self.proj(x)))
        for conv in self.convs:
            out = conv(g, h)
            if out.dim() == 3:            # GATConv returns (N, heads, out_per_head)
                out = out.flatten(1)
            h = (h + out) if self.residual else out
            h = F.relu(h)
            h = self.dropout(h)
        return self.head(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arch", choices=["GCN", "GAT"], required=True)
    ap.add_argument("--n_epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--weight_decay", type=float, default=0.001)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--residual", default="true", choices=["true", "false"],
                    help='Residual skip connection; the main configuration is true, and the isomorphic control also defaults to true (consistent criterion)')
    args = ap.parse_args()
    residual = args.residual == "true"

    set_seed(args.seed)
    device = th.device("cuda", args.gpu) if (args.gpu >= 0 and th.cuda.is_available()) else th.device("cpu")

    g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = U._load_review_node_classification_data(
        Path("data") / args.dataset, edge_weight="ones")
    hg = dgl.to_homogeneous(g, ndata=["x"], edata=[])
    hg = hg.to(device)
    x = hg.ndata["x"].float()
    y = g.nodes["review"].data["y"].long()
    tr, va, te = train_nid["review"].long(), val_nid["review"].long(), test_nid["review"].long()
    # Key point: to_homogeneous renumbers nodes (in type order), so review nodes have an offset.
    # Using the review id directly as the isomorphism id would mean "computing the review loss from the paper node's output", which the model cannot learn.
    # Explicitly build the review id → isomorphic id mapping here (order within the same type is preserved).
    ntype = hg.ndata[dgl.NTYPE].cpu().numpy()
    nid = hg.ndata[dgl.NID].cpu().numpy()
    review_type = list(g.ntypes).index("review")
    homo_of_review = np.full(g.num_nodes("review"), -1, dtype=np.int64)
    sel = np.where(ntype == review_type)[0]
    homo_of_review[nid[sel]] = sel
    if (homo_of_review < 0).any():
        raise SystemExit('Some review nodes are not mapped to isomorphic ids')
    tr_h = th.from_numpy(homo_of_review[tr.numpy()])
    va_h = th.from_numpy(homo_of_review[va.numpy()])
    te_h = th.from_numpy(homo_of_review[te.numpy()])
    print('%s isomorphic arm | isomorphic nodes %d / edges %d | review offset %d | input dimension %d | train %d val %d test %d'
          % (args.arch, hg.num_nodes(), hg.num_edges(), int(sel[0]), x.shape[1], len(tr), len(va), len(te)),
          flush=True)

    run_args = {"model": "%s(homog)" % args.arch, "arm_hint": "T-%s" % args.arch, "dataset": args.dataset,
                "seed": args.seed, "edge_feature": "none", "edge_feature_cols": None,
                "edge_weight": "ones", "residual": "n/a(homog)", "split_by_paper": True,
                "n_epochs": args.n_epochs, "patience": args.patience, "batch_size": "full",
                "lr": args.lr, "weight_decay": args.weight_decay, "dropout": args.dropout,
                "hidden_dim": args.hidden_dim, "n_layers": args.n_layers, "n_heads": args.n_heads,
                "residual": args.residual, "batch": "full", "context_encoder": "mean"}
    base = Path("./saves/MECCH") / args.dataset
    base.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name) for p in base.iterdir() if p.is_dir() and p.name.isdigit()]
    dir_path = base / str(max(nums) + 1 if nums else 1)
    dir_path.mkdir()
    (dir_path / "run_args.json").write_text(json.dumps(run_args, ensure_ascii=False, indent=2), encoding="utf-8")

    model = HomogNet(x.shape[1], hidden=args.hidden_dim, n_layers=args.n_layers, dropout=args.dropout,
                     arch=args.arch, n_heads=args.n_heads, residual=residual).to(device)
    opt = th.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    stopper = EU.EarlyStopping(patience=args.patience, mode="score", verbose=True,
                               save_path=str(dir_path / "checkpoint.pt"))
    ydev = y.to(device)
    t0 = time.time()
    epochs_ran = 0
    for epoch in range(args.n_epochs):
        epochs_ran = epoch + 1
        model.train()
        logits = model(hg, x)
        loss = F.cross_entropy(logits[tr_h.to(device)], ydev[tr])
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with th.no_grad():
            logits = model(hg, x)
            va_l = logits[va_h.to(device)].cpu().numpy()
            val_acc, val_auroc, val_macro_f1, val_micro_f1 = EU.classification_scores(y[va].numpy(), va_l)
        print("Epoch {:05d} | Val_Acc {:.4f} | Val_AUROC {:.4f} | Macro-F1 {:.4f} | Micro-F1 {:.4f}".format(
            epoch, val_acc, val_auroc, val_macro_f1, val_micro_f1), flush=True)
        stopper((val_macro_f1 + val_micro_f1) / 2, model)
        if stopper.early_stop:
            print("Early stopping!", flush=True)
            break

    model.load_state_dict(th.load(str(dir_path / "checkpoint.pt")))
    model.eval()
    with th.no_grad():
        logits = model(hg, x)
        te_l = logits[te_h.to(device)]
        test_acc, test_auroc, test_macro_f1, test_micro_f1 = EU.classification_scores(y[te].numpy(),
                                                                                     te_l.cpu().numpy())
        prob = th.softmax(te_l, dim=-1).cpu().numpy()
    with dir_path.joinpath("result.txt").open("w") as f:
        f.write("Acc: {:.4f}\n".format(test_acc))
        f.write("AUROC: {:.4f}\n".format(test_auroc))
        f.write("Macro-F1: {:.4f}\n".format(test_macro_f1))
        f.write("Micro-F1: {:.4f}\n".format(test_micro_f1))
        f.write("Epochs: {}\n".format(epochs_ran))
        f.write("WallSeconds: {:.1f}\n".format(time.time() - t0))
    with dir_path.joinpath("test_predictions.npz").open("wb") as f:
        np.savez(f, node_id=te.numpy().astype(np.int64), logits=te_l.cpu().numpy(), prob=prob,
                 label=y[te].numpy().astype(np.int64))
    print('Done %s | Acc %.4f | AUROC %.4f | Macro-F1 %.4f | %d epochs | %.0f seconds'
          % (dir_path, test_acc, test_auroc, test_macro_f1, epochs_ran, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
