# 对两个 run 的测试集预测做按论文的 cluster bootstrap，给出 AUROC 差值的置信区间。
# 论文归属直接从 --dataset 指向的图里取 (paper, has, review) 边，避免靠行号猜。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python cluster_bootstrap.py --a saves/MECCH/tune400_2type_paper/12 --b saves/MECCH/tune400_2type_paper/5 --n_boot 2000

import argparse
import json
from pathlib import Path

import dgl
import numpy as np
from sklearn.metrics import roc_auc_score


def load_preds(run_dir):
    z = np.load(Path(run_dir) / "test_predictions.npz", allow_pickle=False)
    keys = list(z.keys())
    nid_key = None
    for cand in ("node_id", "nid", "nids", "nodes"):
        if cand in keys:
            nid_key = cand
            break
    if nid_key is None:
        raise SystemExit("test_predictions.npz 里没有节点 id（实际键：%s）" % keys)
    return z["prob"][:, 1].astype(np.float64), z["label"].astype(np.int64), z[nid_key].astype(np.int64)


def paper_of_review(dataset):
    glist, _ = dgl.load_graphs("data/%s/graph.bin" % dataset)
    g = glist[0]
    out = np.full(g.num_nodes("review"), -1, dtype=np.int64)
    p, r = g.edges(etype=("paper", "has", "review"))
    out[r.numpy().astype(np.int64)] = p.numpy().astype(np.int64)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="A 的 run 目录（算 A − B）")
    ap.add_argument("--b", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ra = json.loads((Path(args.a) / "run_args.json").read_text(encoding="utf-8"))
    pa, ya, na = load_preds(args.a)
    pb, yb, nb = load_preds(args.b)
    if not (np.array_equal(ya, yb) and np.array_equal(na, nb)):
        raise SystemExit("两个 run 的测试集不一致，无法配对")
    auroc_a, auroc_b = roc_auc_score(ya, pa), roc_auc_score(yb, pb)
    print("A: %s | 测试 AUROC %.4f" % (args.a, auroc_a))
    print("B: %s | 测试 AUROC %.4f" % (args.b, auroc_b))
    print("点估计差值 A − B: %+.4f" % (auroc_a - auroc_b))

    por = paper_of_review(ra["dataset"])
    groups = por[na]
    if (groups < 0).any():
        raise SystemExit("有测试节点取不到论文归属")
    uniq = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.RandomState(args.seed)
    diffs = []
    for _ in range(args.n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        if len(np.unique(ya[idx])) < 2:
            continue
        diffs.append(roc_auc_score(ya[idx], pa[idx]) - roc_auc_score(yb[idx], pb[idx]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print("按论文 cluster bootstrap 的差值 95%% 区间: [%+.4f, %+.4f]（%d 次重采样，测试论文 %d 篇，测试行 %d）" % (
        lo, hi, len(diffs), len(uniq), len(ya)))
    print("区间不含 0（即差异在 95%% 水平上可辨）: %s" % (not (lo <= 0 <= hi)))


if __name__ == "__main__":
    main()
