# Graph artifact check (for G1 acceptance): compare the size, split list, feature definition, and content summary of several graphs side by side.
# Do four things:
# 1. Read meta.json and report n_papers/row count/feature fit range/split sizes;
# 2. Take SHA256 of the paper split list (sorted and concatenated) and compare across figures: two-class and three-class figures must use the same paper grouping;
# 3. Call content_digest.graph_digest for the content digest (for cross-machine comparison, not file hashes);
# 4. Check row by row against the CSV: does review node i's label equal the label in CSV row i (the full graph is unfiltered, so this should be the identity mapping).
# Usage (server, working dir ~/trustreview/proj):
#   python verify_graphs.py --dirs data/all_2type_paper,data/all_3type_paper,data/all_2type_paper_ft \
#       --csv data/rebu_reviews/dataset0416_rebuttal.csv

import argparse
import hashlib
import json
import os

import dgl
import numpy as np
import pandas as pd

from content_digest import graph_digest


def manifest_sha(papers):
    ids = sorted(str(p) for p in (papers or []))
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--skip_digest", action="store_true")
    args = ap.parse_args()

    csv_labels = None
    if args.csv:
        df = pd.read_csv(args.csv)
        csv_labels = df["label"].to_numpy().astype(np.int64)
        print('CSV: %d rows / %d papers' % (len(df), df["Paper_id"].nunique()))

    report = {}
    for d in [x.strip() for x in args.dirs.split(",") if x.strip()]:
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        # The two graph-building scripts use different meta key names: the merged graph uses split_manifest/ntypes/num_edges, the three-type graph uses paper_split_manifest/num_nodes/edge_types
        man = meta.get("paper_split_manifest") or meta.get("split_manifest") or {}
        row = {
            "dir": d,
            "num_nodes": meta.get("num_nodes") or meta.get("ntypes"),
            "num_edges": meta.get("num_edges"),
            "edge_types": meta.get("edge_types") or meta.get("etypes"),
            "feature": meta.get("feature"),
            "split_sizes": meta.get("split_sizes"),
            "seed": meta.get("seed"),
            "paper_text": (meta.get("feature") or {}).get("paper_text"),
            "manifest_sha": {k: manifest_sha(v) for k, v in sorted(man.items())} if man else None,
        }
        if not args.skip_digest:
            g = dgl.load_graphs(os.path.join(d, "graph.bin"))[0][0]
            row["graph_ntypes"] = list(g.ntypes)
            row["graph_num_nodes"] = {nt: int(g.num_nodes(nt)) for nt in g.ntypes}
            row["graph_num_edges"] = {str(e): int(g.num_edges(e)) for e in g.canonical_etypes}
            lab = g.nodes["review"].data["label"].numpy().astype(np.int64)
            info = {"n_review_nodes": int(len(lab)),
                    "matches_csv_row_order": bool(csv_labels is not None and len(lab) == len(csv_labels)
                                                  and np.array_equal(lab, csv_labels))}
            if "row_id" in g.nodes["review"].data:
                rid = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
                info["row_id_is_identity"] = bool(np.array_equal(rid, np.arange(len(rid))))
            row["label_row_identity"] = info
            del g
        if not args.skip_digest:
            row["content_digest"] = graph_digest(os.path.join(d, "graph.bin"))["digest"][:32]
        report[d] = row
        print(json.dumps({d: row}, ensure_ascii=False, indent=2))

    # Cross-graph comparison
    dirs = list(report)
    if len(dirs) > 1:
        print('== Cross-figure comparison ==')
        base = report[dirs[0]]
        for d in dirs[1:]:
            r = report[d]
            same_man = (r["manifest_sha"] == base["manifest_sha"]) if base["manifest_sha"] else None
            print('%s vs %s: split manifest consistent=%s | row counts %s vs %s | feature fitting %s vs %s | paper-side text %s vs %s'
                  % (dirs[0], d, same_man,
                     (base["split_sizes"] or {}).get("train_rows"),
                     (r["split_sizes"] or {}).get("train_rows"),
                     (base["feature"] or {}).get("fit_scope"), (r["feature"] or {}).get("fit_scope"),
                     base["paper_text"], r["paper_text"]))


if __name__ == "__main__":
    main()
