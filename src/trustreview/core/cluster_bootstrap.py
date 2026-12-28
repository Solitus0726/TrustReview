# Run a paper-level cluster bootstrap on the test-set predictions of the two runs to give a confidence interval for the AUROC difference.
# Paper membership is taken directly from the (paper, has, review) edges in the graph pointed to by --dataset, avoiding guessing from row numbers.
# Usage (server, working dir ~/trustreview/proj):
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
        raise SystemExit('test_predictions.npz has no node id (actual keys: %s)' % keys)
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
    ap.add_argument("--a", required=True, help="A's run directory (for computing A − B)")
    ap.add_argument("--b", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ra = json.loads((Path(args.a) / "run_args.json").read_text(encoding="utf-8"))
    pa, ya, na = load_preds(args.a)
    pb, yb, nb = load_preds(args.b)
    if not (np.array_equal(ya, yb) and np.array_equal(na, nb)):
        raise SystemExit('The two runs have inconsistent test sets; cannot pair')
    auroc_a, auroc_b = roc_auc_score(ya, pa), roc_auc_score(yb, pb)
    print('A: %s | test AUROC %.4f' % (args.a, auroc_a))
    print('B: %s | test AUROC %.4f' % (args.b, auroc_b))
    print('point estimate difference A − B: %+.4f' % (auroc_a - auroc_b))

    por = paper_of_review(ra["dataset"])
    groups = por[na]
    if (groups < 0).any():
        raise SystemExit('Some test nodes cannot be mapped to paper attribution')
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
    print('95%% interval of the difference from paper cluster bootstrap: [%+.4f, %+.4f] (%d resamples, %d test papers, %d test rows)' % (
        lo, hi, len(diffs), len(uniq), len(ya)))
    print('Interval does not contain 0 (i.e., the difference is discernible at the 95%% level): %s' % (not (lo <= 0 <= hi)))


if __name__ == "__main__":
    main()
