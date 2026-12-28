#!/usr/bin/env python3
"""Export an E8 DGL graph to a DGL-free, E10-only numeric cache.

Run this small utility with the old E4 environment.  It only reads the E8
graph and writes numeric arrays needed by the DCMGNN runner.  The review
feature slice deliberately drops the five M4 consistency columns.
"""

import argparse
import time
from pathlib import Path

import dgl
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default=str(
        Path(__file__).resolve().parents[2] / "E8" / "data" / "graphs" / "fixed" / "B" / "graph.bin"
    ))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    t0 = time.time()
    graph = dgl.load_graphs(args.graph)[0][0]
    if list(graph.ntypes) != ["paper", "review"]:
        raise ValueError("unexpected node types: %r" % (graph.ntypes,))
    required_etypes = {
        ("paper", "has", "review"),
        ("review", "about", "paper"),
    }
    if set(graph.canonical_etypes) != required_etypes:
        raise ValueError("unexpected edge types: %r" % (graph.canonical_etypes,))

    paper_all = graph.nodes["paper"].data["feat"].detach().cpu().numpy()
    review_all = graph.nodes["review"].data["feat"].detach().cpu().numpy()
    paper_feat = np.asarray(paper_all[:, :5000], dtype=np.float32)
    review_feat = np.asarray(review_all[:, :5000], dtype=np.float32)
    if not np.isfinite(paper_feat).all() or not np.isfinite(review_feat).all():
        raise ValueError("non-finite E8 graph feature")
    if paper_feat.shape[1] != 5000 or review_feat.shape[1] != 5000:
        raise ValueError("E10 graph feature must have 5000 columns")

    paper_idx, review_idx = graph.all_edges(etype=("paper", "has", "review"))
    paper_idx = paper_idx.detach().cpu().numpy().astype(np.int64)
    review_idx = review_idx.detach().cpu().numpy().astype(np.int64)
    about_src, about_dst = graph.all_edges(etype=("review", "about", "paper"))
    if not np.array_equal(review_idx, about_src.detach().cpu().numpy()):
        raise ValueError("has/about are not complementary on the same pairs")
    if not np.array_equal(paper_idx, about_dst.detach().cpu().numpy()):
        raise ValueError("has/about are not complementary on the same pairs")

    labels = graph.nodes["review"].data["label"].detach().cpu().numpy().astype(np.int64)
    masks = {}
    for name in ("train_mask", "val_mask", "test_mask"):
        masks[name] = graph.nodes["review"].data[name].detach().cpu().numpy().astype(bool)
    if np.any(masks["train_mask"] & masks["val_mask"]):
        raise ValueError("train/val overlap")
    if np.any((masks["train_mask"] | masks["val_mask"]) & masks["test_mask"]):
        raise ValueError("test overlap")
    if not np.any(masks["train_mask"]) or not np.any(masks["val_mask"]) or not np.any(masks["test_mask"]):
        raise ValueError("empty labeled split")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as handle:
        np.savez(
            handle,
            paper_feat=paper_feat,
            review_feat=review_feat,
            paper_idx=paper_idx,
            review_idx=review_idx,
            labels=labels,
            train_mask=masks["train_mask"],
            val_mask=masks["val_mask"],
            test_mask=masks["test_mask"],
        )
    print(
        "EXPORTED",
        str(out),
        "paper", paper_feat.shape,
        "review", review_feat.shape,
        "edges", len(paper_idx),
        "train/val/test", [int(masks[name].sum()) for name in ("train_mask", "val_mask", "test_mask")],
        "elapsed %.1fs" % (time.time() - t0),
        flush=True,
    )


if __name__ == "__main__":
    main()
