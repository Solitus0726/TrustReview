# Length-matched subtype evaluation: in the "original real vs. concatenated fake" pair, match each fake review with the real review closest in word count (without replacement),
# Recompute AUC on the matched subset to answer whether "the gain from internal consistency is just length reworded".
# Also report the AUC of unmatched rows (all rows of that pair) as a reference, and compute a resampling interval for "new arm vs W1f" grouped by paper.
# Usage (server, working dir ~/trustreview/proj):
#   python length_matched_eval.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt \
#       --arms "W1f=40,45,52" "C2=118,128,138" "ROB=151,152,153" --n_boot 2000

import argparse
import json
import os

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def paper_of_review(dataset):
    glist, _ = dgl.load_graphs("data/%s/graph.bin" % dataset)
    g = glist[0]
    por = np.full(g.num_nodes("review"), -1, dtype=np.int64)
    p, r = g.edges(etype=("paper", "has", "review"))
    por[r.numpy().astype(np.int64)] = p.numpy().astype(np.int64)
    return g.nodes["review"].data["row_id"].numpy().astype(np.int64), por


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--dataset", default="tune400_2type_paper")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
    df = df[df.Paper_id.isin(want)]
    words = {int(i): float(len(str(r).split())) for i, r in zip(df.index, df["review"])}
    src = {int(i): str(s) for i, s in zip(df.index, df["source"])}
    lab = {int(i): int(v) for i, v in zip(df.index, df["label"])}
    row_of_node, paper_of_node = paper_of_review(args.dataset)

    arms = {}
    for spec in args.arms:
        name, dirs = spec.split("=", 1)
        runs = []
        for d in dirs.split(","):
            dd = "saves/MECCH/%s/%s" % (args.dataset, d.strip())
            z = np.load(os.path.join(dd, "test_predictions.npz"), allow_pickle=False)
            nid = z["node_id"].astype(np.int64)
            runs.append({"dir": dd, "rows": row_of_node[nid], "papers": paper_of_node[nid],
                         "prob": z["prob"][:, 1].astype(np.float64), "label": z["label"].astype(np.int64)})
        arms[name] = runs

    def pair_mask(rows):
        return np.array([((lab[int(r)] == 1) and src[int(r)] == "concatenate")
                         or ((lab[int(r)] == 0) and src[int(r)] == "original_review") for r in rows])

    def matched_indices(rows, papers):
        # Greedy nearest-neighbor matching: pair each concatenated fake with an unused real review by log word-count distance
        fake = np.where(np.array([lab[int(r)] == 1 and src[int(r)] == "concatenate" for r in rows]))[0]
        real = np.where(np.array([lab[int(r)] == 0 and src[int(r)] == "original_review" for r in rows]))[0]
        used, keep = set(), []
        w = {i: np.log(max(words[int(rows[i])], 1.0)) for i in np.r_[fake, real]}
        for f in sorted(fake, key=lambda i: w[i]):
            best, bestd = None, 1e9
            for r in real:
                if r in used:
                    continue
                d = abs(w[f] - w[r])
                if d < bestd:
                    best, bestd = r, d
            if best is not None:
                used.add(best)
                keep += [f, best]
        return np.array(sorted(set(keep)), dtype=np.int64)

    print('=== AUC of each arm on the spliced-fake vs raw-real pair (all rows of that pair / after length matching) ===')
    out = {"arms": {}, "compare": {}}
    for name, runs in arms.items():
        line = "  %-6s" % name
        per_seed_all, per_seed_match, match_n = [], [], 0
        for r in runs:
            mask = pair_mask(r["rows"])
            y, p = r["label"][mask], r["prob"][mask]
            keep = matched_indices(r["rows"][mask], r["papers"][mask])
            y2, p2 = y[keep], p[keep]
            match_n = len(y2)
            per_seed_all.append(float(roc_auc_score(y, p)))
            per_seed_match.append(float(roc_auc_score(y2, p2)))
            line += ' | seed%s all %.4f matched %.4f' % (r["dir"].split("/")[-1], per_seed_all[-1], per_seed_match[-1])
        print(line)
        out["arms"][name] = {"auc_all": per_seed_all, "auc_matched": per_seed_match,
                             "matched_rows": match_n,
                             "mean_all": float(np.mean(per_seed_all)),
                             "mean_matched": float(np.mean(per_seed_match))}
    print()
    print('  Mean:')
    for name, v in out["arms"].items():
        print('    %-6s all %.4f | after length matching %.4f (matched %d rows)' % (
            name, v["mean_all"], v["mean_matched"], v["matched_rows"]))

    # Paired difference vs W1f (after length matching), resampled by paper group
    base = "W1f"
    for name, runs in arms.items():
        if name == base:
            continue
        d = [x - y for x, y in zip(out["arms"][name]["auc_matched"], out["arms"][base]["auc_matched"])]
        print()
        print('=== %s vs %s (after length matching, per seed %s, mean %+.4f) ===' % (
            name, base, " ".join("%+.4f" % x for x in d), float(np.mean(d))))
        r0, b0 = runs[0], arms[base][0]
        mask = pair_mask(r0["rows"])
        rows, papers = r0["rows"][mask], r0["papers"][mask]
        keep = matched_indices(rows, papers)
        rows, papers = rows[keep], papers[keep]
        p_new = r0["prob"][mask][keep]
        p_base = b0["prob"][pair_mask(b0["rows"])][matched_indices(b0["rows"][pair_mask(b0["rows"])],
                                                                   b0["papers"][pair_mask(b0["rows"])])]
        y = r0["label"][mask][keep]
        groups = papers
        uniq = np.unique(groups)
        idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
        rng = np.random.RandomState(0)
        diffs = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by_group[g] for g in pick])
            if len(np.unique(y[idx])) < 2:
                continue
            diffs.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_base[idx]))
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print('   resampling interval [%+.4f, %+.4f] | positive %.3f | valid %d times' % (lo, hi, (diffs > 0).mean(), len(diffs)))
        out["compare"]["%s|%s" % (name, base)] = {
            "per_seed": d, "mean": float(np.mean(d)),
            "ci95": [float(lo), float(hi)], "share_positive": float((diffs > 0).mean()),
            "n_rows": int(len(y))}

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")
        print("""
Wrote %s""" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
