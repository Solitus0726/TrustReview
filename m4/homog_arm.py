# C 组的同构基线（GCN / GAT）：把 paper/review 两类节点映射到同一空间、去掉类型专属聚合与元路径，
# 在二部图上做普通 GCN / GAT。其余预算与图臂一致（轮数上限 500、patience 50、早停准则
# (val_macro_f1+val_micro_f1)/2、Adam lr 0.005 / wd 0.001、dropout 0.5、同一批 seed）。
# 说明（写进报告）：同构模型没有元路径与邻居采样，一次前向覆盖全图，因此按 full-batch 训练
# （16.6k 节点，显存很小）；这是这一格的固有差别，不是把预算改小。
# 特色差异只在聚合方式：GCN 用 dgl.nn.GraphConv（对称归一化）、GAT 用 dgl.nn.GATConv（4 头 × 16 维）。
# 用法（服务器，工作目录 ~/trustreview/proj）：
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
        # 两类节点特征维度相同（同一份 5000 维 TF-IDF 空间），共用一个输入投影 = 映射到同一空间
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
        # 与主配置同口径：残差跳连（主案的 --residual true）。不开残差时两层异质/同构聚合都会退化成常数预测器，
        # 这条在两类图合并的探针里已经踩过，这里默认开。
        self.residual = residual

    def forward(self, g, x):
        h = self.dropout(F.relu(self.proj(x)))
        for conv in self.convs:
            out = conv(g, h)
            if out.dim() == 3:            # GATConv 返回 (N, heads, out_per_head)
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
                    help="残差跳连；主配置是 true，同构对照也默认 true（口径一致）")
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
    # 关键：to_homogeneous 给节点重新编号（按类型顺序），评审节点有偏移量。
    # 直接把评审 id 当同构 id 用会变成"拿论文节点的输出算评审的损失"，模型必然学不出来——
    # 这里显式建立 评审 id → 同构 id 的映射（同类型内顺序保持不变）。
    ntype = hg.ndata[dgl.NTYPE].cpu().numpy()
    nid = hg.ndata[dgl.NID].cpu().numpy()
    review_type = list(g.ntypes).index("review")
    homo_of_review = np.full(g.num_nodes("review"), -1, dtype=np.int64)
    sel = np.where(ntype == review_type)[0]
    homo_of_review[nid[sel]] = sel
    if (homo_of_review < 0).any():
        raise SystemExit("有评审节点没映射到同构 id")
    tr_h = th.from_numpy(homo_of_review[tr.numpy()])
    va_h = th.from_numpy(homo_of_review[va.numpy()])
    te_h = th.from_numpy(homo_of_review[te.numpy()])
    print("%s 同构臂 | 同构节点 %d / 边 %d | 评审偏移 %d | 输入维度 %d | 训练 %d 验证 %d 测试 %d"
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
    print("完成 %s | Acc %.4f | AUROC %.4f | Macro-F1 %.4f | %d 轮 | %.0f 秒"
          % (dir_path, test_acc, test_auroc, test_macro_f1, epochs_ran, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
