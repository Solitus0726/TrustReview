#!/usr/bin/env python3
# Build the E10 original-dataset context from the first-stage 5000-dim graph.
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import dgl
import numpy as np
import pandas as pd


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-graph", required=True)
    ap.add_argument("--source-csv", required=True)
    ap.add_argument("--source-split", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    graph_out = out / "graph.bin"
    src = Path(args.source_graph)
    if graph_out.resolve() != src.resolve():
        shutil.copy2(src, graph_out)
    if sha256_file(src) != sha256_file(graph_out):
        raise ValueError("copied graph SHA256 mismatch")
    graph, _ = dgl.load_graphs(str(graph_out))
    assert len(graph) == 1
    g = graph[0]
    assert list(g.ntypes) == ["paper", "review"]
    assert set(g.canonical_etypes) == {("paper", "has", "review"), ("review", "about", "paper")}
    n_paper = int(g.num_nodes("paper"))
    n_review = int(g.num_nodes("review"))
    assert (n_paper, n_review) == (2896, 13747)
    paper_feat = g.nodes["paper"].data["feat"].detach().cpu().numpy()
    review_feat = g.nodes["review"].data["feat"].detach().cpu().numpy()
    assert paper_feat.shape == (2896, 5000) and review_feat.shape == (13747, 5000)
    assert np.isfinite(paper_feat).all() and np.isfinite(review_feat).all()
    row_id = g.nodes["review"].data["row_id"].detach().cpu().numpy()
    assert np.array_equal(row_id, np.arange(13747))
    split = pd.read_csv(args.source_split)
    data = pd.read_csv(args.source_csv)
    assert len(split) == 13747 and len(data) == 13747
    assert split["row_id"].tolist() == list(range(13747))
    assert data["Paper_id"].astype(str).tolist() == split["Paper_id"].astype(str).tolist()
    labels = g.nodes["review"].data["label"].detach().cpu().numpy().astype(np.int64)
    assert np.array_equal(labels, split["label"].to_numpy())
    names = {"train": "train", "validation": "val", "test": "test"}
    masks = {}
    counts = {}
    papers = {}
    positives = {}
    for split_name, short in names.items():
        mask = g.nodes["review"].data[short + "_mask"].detach().cpu().numpy().astype(bool)
        exp = split["split"].eq(split_name).to_numpy()
        assert np.array_equal(mask, exp)
        masks[short] = int(mask.sum())
        counts[short] = int(mask.sum())
        papers[short] = int(split.loc[mask, "Paper_id"].nunique())
        positives[short] = int(labels[mask].sum())
    assert [masks[k] for k in ("train", "val", "test")] == [9629, 2051, 2067]
    assert [papers[k] for k in ("train", "val", "test")] == [2027, 434, 435]
    assert [positives[k] for k in ("train", "val", "test")] == [4623, 977, 992]
    hp, hr = g.edges(etype=("paper", "has", "review"))
    ap_src, ap_dst = g.edges(etype=("review", "about", "paper"))
    assert len(hp) == len(ap_src) == n_review
    assert np.array_equal(hr.numpy(), ap_src.numpy()) and np.array_equal(hp.numpy(), ap_dst.numpy())
    meta = {
        "context": "original_fixed", "protocol": "original",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_graph": str(src.resolve()), "source_graph_sha256": sha256_file(src),
        "source_csv": str(Path(args.source_csv).resolve()), "source_csv_sha256": sha256_file(args.source_csv),
        "source_split": str(Path(args.source_split).resolve()), "source_split_sha256": sha256_file(args.source_split),
        "split_method": "E1 fixed paper-level 70/15/15 split from e1_split.csv",
        "n_papers": n_paper, "n_reviews": n_review,
        "masks": masks, "paper_counts": papers, "positive_counts": positives,
        "target_node_base": 0,
        "target_order": [f"S{i}" for i in range(n_review)],
        "target_paper_order": sorted(data["Paper_id"].astype(str).unique().tolist()),
        "graph_tfidf_vocab_size": 5000,
        "graph_tfidf_note": "Original E4 two-type graph base node attributes; exactly 5000 columns, no M4 five consistency columns",
        "graph_sha256": sha256_file(graph_out),
        "n_ntypes": 2, "n_etypes": 2,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E10_ORIGINAL_CONTEXT_OK", json.dumps({
        "out": str(out), "n_papers": n_paper, "n_reviews": n_review,
        "masks": masks, "paper_counts": papers, "positive_counts": positives,
        "graph_sha256": meta["graph_sha256"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
