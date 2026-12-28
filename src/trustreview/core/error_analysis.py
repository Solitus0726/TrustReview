# Error analysis: where the current best configuration (W1f) fails on the test set, to inform what explicit features could be added.
# - Compute AUC by source type (original real vs spliced fake / original real vs LLM fake / LLM real vs LLM fake)
# - Confusion counts at threshold 0.5, listing false positives (real judged fake) and false negatives (fake judged real)
# - Each error case includes: source, probability, review word count, lexical consistency score (z of W1_lexical), and whether it was influenced by same-paper reviews other than the rater
# Usage (server, working dir ~/trustreview/proj):
#   python error_analysis.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt \
#       --runs saves/MECCH/tune400_2type_paper/40 saves/MECCH/tune400_2type_paper/45 \
#       --lex_npz data/arm_weights/W1_lexical.npz --show 12

import argparse
import json
import os

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def load_run(run_dir):
    z = np.load(os.path.join(run_dir, "test_predictions.npz"), allow_pickle=False)
    nid = None
    for cand in ("node_id", "nid", "nids", "nodes"):
        if cand in z:
            nid = z[cand].astype(np.int64)
            break
    return nid, z["prob"][:, 1].astype(np.float64), z["label"].astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--dataset", default="tune400_2type_paper")
    ap.add_argument("--lex_npz", default=None)
    ap.add_argument("--show", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
    # Keep the original CSV row number: review.row_id in the graph is the original row number assigned before filtering
    df = df[df.Paper_id.isin(want)]
    df["_row_id"] = df.index.to_numpy()

    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    review_row_id = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    p_idx, r_idx = g.edges(etype=("paper", "has", "review"))
    paper_of_review = np.full(g.num_nodes("review"), -1, dtype=np.int64)
    paper_of_review[r_idx.numpy().astype(np.int64)] = p_idx.numpy().astype(np.int64)

    lex = None
    if args.lex_npz:
        z = np.load(args.lex_npz, allow_pickle=False)
        lex = dict(zip(z["row_id"].astype(np.int64).tolist(), z["z"].astype(float).tolist()))

    print('=== Per-run subtype AUC (test set, positive class = real) ===')
    for rd in args.runs:
        nid, prob, label = load_run(rd)
        rows = review_row_id[nid]
        sub = df.set_index("_row_id").loc[rows]
        src = sub["source"].astype(str).to_numpy()
        lab = label
        line = "  %-42s n=%d" % (rd, len(lab))
        for name, m in (('Raw real vs concatenated fake', (lab == 0) & (src == "original_review") | ((lab == 1) & (src == "concatenate"))),
                        ('Raw real vs LLM fake', (lab == 0) & (src == "original_review") | ((lab == 1) & (src == "LLM"))),
                        ('LLM real vs LLM fake', (((lab == 0) & (src == "LLM")) | ((lab == 1) & (src == "LLM"))))):
            if m.sum() > 0 and len(set(lab[m].tolist())) > 1:
                line += " | %s %.4f (n=%d)" % (name, roc_auc_score(1 - lab[m], prob[m]), int(m.sum()))
        print(line)

    print()
    print('=== Error cases across three seeds (threshold 0.5) ===')
    all_fp, all_fn = [], []
    for rd in args.runs:
        nid, prob, label = load_run(rd)
        rows = review_row_id[nid]
        pred = (prob >= 0.5).astype(int)
        fp = np.where((pred == 1) & (label == 0))[0]
        fn = np.where((pred == 0) & (label == 1))[0]
        print('  %s: real judged fake %d items / fake judged real %d items (test %d items)' % (rd, len(fp), len(fn), len(label)))
        for i in fp:
            all_fp.append((rd, int(rows[i]), float(prob[i]), "FP"))
        for i in fn:
            all_fn.append((rd, int(rows[i]), float(prob[i]), "FN"))

    by_row = {}
    for rd, rid, p, kind in all_fp + all_fn:
        by_row.setdefault(rid, []).append((kind, p, rd))
    hit = sorted(by_row.items(), key=lambda kv: -len(kv[1]))

    print()
    print('=== Reviews misclassified on all three seeds (most worth looking at) ===')
    idx = df.set_index("_row_id")
    for rid, hits in hit[:args.show]:
        r = idx.loc[rid]
        words = len(str(r["review"]).split())
        kinds = ",".join(sorted({h[0] for h in hits}))
        zlex = lex.get(rid) if lex else None
        print('  row %-6d %-5s src=%-16s word count %-5d lexical z %s | %s' % (
            rid, kinds, str(r["source"]), words,
            "None" if zlex is None else "%+.3f" % zlex,
            str(r["review"])[:110].replace("\n", " ")))
    print()
    print('  Reviews wrong 3 times: %d total; wrong 2 times: %d; wrong 1 time: %d' % (
        sum(1 for _, h in hit if len(h) == 3), sum(1 for _, h in hit if len(h) == 2),
        sum(1 for _, h in hit if len(h) == 1)))


if __name__ == "__main__":
    main()
