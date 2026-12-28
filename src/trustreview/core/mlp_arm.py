# Group C graph-free arms (T0 / T1-raw / T1-z): same MLP implementation, input = the review's own text feature tensor (the same one used by the graph arms)
# Concatenate the corresponding consistency columns (T1-raw uses unstandardized raw quantities, T1-z uses within-paper z, T0 does not concatenate).
# Budget matches the graph arms: Adam(lr 0.005, wd 0.001), batch 128, at most 500 epochs, patience 50,
# Early stopping criterion (val_macro_f1 + val_micro_f1)/2, dropout 0.5, same set of seeds, and train/val/test masks taken directly from the graph.
# Archives follow the same directory convention (saves/MECCH/<dataset>/<n>/), with model=MLP and arm_hint in run_args.json,
# Makes it easy for index_runs.py to distinguish (will not be confused with the graph arms M0/M1).
# Usage (server, working dir ~/trustreview/proj):
#   python mlp_arm.py --dataset all_2type_paper --gpu 1 --seed 0 --arm T1-z \
#       --feat data/arm_weights/feat_all.npz --cols z

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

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


class MLP(th.nn.Module):
    def __init__(self, in_dim, hidden=64, n_class=2, dropout=0.5):
        super().__init__()
        self.net = th.nn.Sequential(
            th.nn.Linear(in_dim, hidden), th.nn.ReLU(), th.nn.Dropout(dropout),
            th.nn.Linear(hidden, n_class))

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", required=True, choices=["T0", "T1-raw", "T1-z"])
    ap.add_argument("--feat", default="")
    ap.add_argument("--cols", default="")
    ap.add_argument("--n_epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--weight_decay", type=float, default=0.001)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--hidden_dim", type=int, default=64)
    args = ap.parse_args()

    set_seed(args.seed)
    device = th.device("cuda", args.gpu) if (args.gpu >= 0 and th.cuda.is_available()) else th.device("cpu")

    feat_arg = args.feat if (args.feat and args.arm != "T0") else "none"
    cols = args.cols if (args.cols and args.arm != "T0") else "z"
    g, in_dim_dict, out_dim, train_nid, val_nid, test_nid = U._load_review_node_classification_data(
        Path("data") / args.dataset, edge_weight="ones", edge_feature=feat_arg, edge_feature_cols=cols)

    x = g.nodes["review"].data["x"].float()
    y = g.nodes["review"].data["y"].long()
    tr = train_nid["review"].long()
    va = val_nid["review"].long()
    te = test_nid["review"].long()
    x, y = x.to(device), y.to(device)
    tr, va, te = tr.to(device), va.to(device), te.to(device)
    print('MLP arm %s | input dim %d | train %d / val %d / test %d | device %s'
          % (args.arm, x.shape[1], len(tr), len(va), len(te), device), flush=True)

    # Archive directory (same convention as the graph arm)
    run_args = {"model": "MLP", "arm_hint": args.arm, "dataset": args.dataset, "seed": args.seed,
                "edge_feature": feat_arg, "edge_feature_cols": (cols if feat_arg != "none" else None),
                "edge_weight": "ones", "residual": "n/a(nograph)", "split_by_paper": True,
                "n_epochs": args.n_epochs, "patience": args.patience, "batch_size": args.batch_size,
                "lr": args.lr, "weight_decay": args.weight_decay, "dropout": args.dropout,
                "hidden_dim": args.hidden_dim, "context_encoder": "mean", "n_layers": 2}
    # Archive directory (same convention as the graph arm: saves/MECCH/<dataset>/<n>/, written by hand rather than through get_save_path's config-file logic)
    base = Path("./saves/MECCH") / args.dataset
    base.mkdir(parents=True, exist_ok=True)
    nums = [int(p.name) for p in base.iterdir() if p.is_dir() and p.name.isdigit()]
    dir_path = base / str(max(nums) + 1 if nums else 1)
    dir_path.mkdir()
    (dir_path / "run_args.json").write_text(json.dumps(run_args, ensure_ascii=False, indent=2), encoding="utf-8")

    model = MLP(x.shape[1], hidden=args.hidden_dim, dropout=args.dropout).to(device)
    opt = th.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    stopper = EU.EarlyStopping(patience=args.patience, mode="score", verbose=True,
                               save_path=str(dir_path / "checkpoint.pt"))
    rng = np.random.RandomState(args.seed)
    t0 = time.time()
    epochs_ran = 0
    for epoch in range(args.n_epochs):
        epochs_ran = epoch + 1
        model.train()
        perm = th.from_numpy(rng.permutation(len(tr))).to(device)
        for i in range(0, len(tr), args.batch_size):
            idx = tr[perm[i:i + args.batch_size]]
            logits = model(x[idx])
            loss = F.cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with th.no_grad():
            vl = model(x[va])
            val_acc, val_auroc, val_macro_f1, val_micro_f1 = EU.classification_scores(
                y[va].cpu().numpy(), vl.cpu().numpy())
        print("Epoch {:05d} | Val_Acc {:.4f} | Val_AUROC {:.4f} | Macro-F1 {:.4f} | Micro-F1 {:.4f}".format(
            epoch, val_acc, val_auroc, val_macro_f1, val_micro_f1), flush=True)
        stopper((val_macro_f1 + val_micro_f1) / 2, model)
        if stopper.early_stop:
            print("Early stopping!", flush=True)
            break

    model.load_state_dict(th.load(str(dir_path / "checkpoint.pt")))
    model.eval()
    with th.no_grad():
        tl = model(x[te])
        test_acc, test_auroc, test_macro_f1, test_micro_f1 = EU.classification_scores(y[te].cpu().numpy(),
                                                                                     tl.cpu().numpy())
        prob = th.softmax(tl, dim=-1).cpu().numpy()
    with dir_path.joinpath("result.txt").open("w") as f:
        f.write("Acc: {:.4f}\n".format(test_acc))
        f.write("AUROC: {:.4f}\n".format(test_auroc))
        f.write("Macro-F1: {:.4f}\n".format(test_macro_f1))
        f.write("Micro-F1: {:.4f}\n".format(test_micro_f1))
        f.write("Epochs: {}\n".format(epochs_ran))
        f.write("WallSeconds: {:.1f}\n".format(time.time() - t0))
    with dir_path.joinpath("test_predictions.npz").open("wb") as f:
        np.savez(f, node_id=te.cpu().numpy().astype(np.int64), logits=tl.cpu().numpy(), prob=prob,
                 label=y[te].cpu().numpy().astype(np.int64))
    print('Done %s | Acc %.4f | AUROC %.4f | Macro-F1 %.4f | %d epochs | %.0f seconds'
          % (dir_path, test_acc, test_auroc, test_macro_f1, epochs_ran, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
