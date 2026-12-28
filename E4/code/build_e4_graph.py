#!/usr/bin/env python
"""Build the E4 three-node graphs from the frozen M4 two-node graph."""

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch


FEATURE_COLS = ["z", "gap_q1", "halfsim_q1", "gap_q3", "halfsim_q3"]
BASE_FEAT_DIM = 5000
AUG_FEAT_DIM = BASE_FEAT_DIM + len(FEATURE_COLS)
EXPECTED_PAPERS = 2896
EXPECTED_REVIEWS = 13747
EXPECTED_REVIEWERS = 13747


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def ordered_unique(values):
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-graph", required=True,
                        help="Frozen M4 two-node graph.bin to use as the node/feature template")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--feat-npz", required=True,
                        help="feat_all.npz with row-level consistency columns")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--variant", choices=["full", "nested"], required=True,
                        help="full=original six directed edges, nested=no reviewer-paper edges")
    parser.add_argument("--dataset-name", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_path = Path(args.base_graph)
    csv_path = Path(args.csv)
    feat_path = Path(args.feat_npz)
    dataset_name = args.dataset_name or out_dir.name

    g2 = dgl.load_graphs(str(base_path))[0][0]
    if g2.ntypes != ["paper", "review"]:
        raise ValueError("base graph node types are {!r}".format(g2.ntypes))
    if g2.num_nodes("paper") != EXPECTED_PAPERS or g2.num_nodes("review") != EXPECTED_REVIEWS:
        raise ValueError("unexpected base graph size")

    df = pd.read_csv(csv_path)
    if len(df) != EXPECTED_REVIEWS:
        raise ValueError("unexpected CSV row count {}".format(len(df)))
    expected_cols = {"Paper_id", "title", "abstract", "reviewer", "review", "label"}
    if expected_cols - set(df.columns):
        raise ValueError("CSV missing {}".format(sorted(expected_cols - set(df.columns))))
    df["Paper_id"] = df["Paper_id"].astype(str)
    df["reviewer"] = df["reviewer"].astype(str)
    labels = df["label"].to_numpy().astype(np.int64)

    review_row_id = g2.nodes["review"].data["row_id"].cpu().numpy().astype(np.int64)
    if not np.array_equal(review_row_id, np.arange(EXPECTED_REVIEWS, dtype=np.int64)):
        raise ValueError("base review row_id is not the frozen row order")
    if not np.array_equal(g2.nodes["review"].data["label"].cpu().numpy(), labels):
        raise ValueError("base review labels do not match CSV")
    for mask_name, expected_split in (("train_mask", "train"), ("val_mask", "validation"), ("test_mask", "test")):
        if int(g2.nodes["review"].data[mask_name].sum()) <= 0:
            raise ValueError("empty {}".format(mask_name))

    # Reviewer ids follow the CSV row order. This dataset has a strict one-to-one mapping.
    reviewer_ids = ordered_unique(df["reviewer"].tolist())
    if len(reviewer_ids) != EXPECTED_REVIEWERS:
        raise ValueError("expected {} unique reviewers, got {}".format(EXPECTED_REVIEWERS, len(reviewer_ids)))
    reviewer_to_nid = {rid: nid for nid, rid in enumerate(reviewer_ids)}
    review_to_reviewer = df["reviewer"].map(reviewer_to_nid).to_numpy().astype(np.int64)
    if not np.array_equal(review_to_reviewer, np.arange(EXPECTED_REVIEWS, dtype=np.int64)):
        raise ValueError("reviewer ids are not one-to-one in row order")

    # Copy the already-frozen M4 base text features and masks from the two-node graph.
    paper_feat = g2.nodes["paper"].data["feat"].detach().cpu().float().clone()
    review_feat_base = g2.nodes["review"].data["feat"].detach().cpu().float().clone()
    if tuple(paper_feat.shape) != (EXPECTED_PAPERS, BASE_FEAT_DIM):
        raise ValueError("unexpected paper feature shape {}".format(tuple(paper_feat.shape)))
    if tuple(review_feat_base.shape) != (EXPECTED_REVIEWS, BASE_FEAT_DIM):
        raise ValueError("unexpected review feature shape {}".format(tuple(review_feat_base.shape)))

    feat_npz = np.load(feat_path, allow_pickle=True)
    npz_row_id = feat_npz["row_id"].astype(np.int64)
    if not np.array_equal(npz_row_id, np.arange(EXPECTED_REVIEWS, dtype=np.int64)):
        raise ValueError("feat_all row_id is not aligned to frozen row order")
    extra = np.stack([feat_npz[col].astype(np.float32) for col in FEATURE_COLS], axis=1)
    if extra.shape != (EXPECTED_REVIEWS, len(FEATURE_COLS)) or not np.isfinite(extra).all():
        raise ValueError("bad extra feature block")
    review_feat = torch.cat([review_feat_base, torch.from_numpy(extra)], dim=1).float()
    if tuple(review_feat.shape) != (EXPECTED_REVIEWS, AUG_FEAT_DIM):
        raise ValueError("unexpected augmented review feature shape")

    # Reviewer input feature: mean of all reviews written by the reviewer. In this one-to-one
    # dataset it must equal the corresponding review's complete 5,005-dimensional vector.
    reviewer_feat = torch.zeros((EXPECTED_REVIEWERS, AUG_FEAT_DIM), dtype=torch.float32)
    counts = torch.zeros(EXPECTED_REVIEWERS, dtype=torch.float32)
    reviewer_index = torch.from_numpy(review_to_reviewer).long()
    reviewer_feat.index_add_(0, reviewer_index, review_feat)
    counts.index_add_(0, reviewer_index, torch.ones(EXPECTED_REVIEWS, dtype=torch.float32))
    if not torch.equal(counts, torch.ones(EXPECTED_REVIEWERS, dtype=torch.float32)):
        raise ValueError("reviewer counts are not all one")
    reviewer_feat = reviewer_feat / counts.unsqueeze(1)
    if not torch.equal(reviewer_feat, review_feat):
        raise ValueError("one-to-one reviewer feature is not identical to its review feature")

    p2r_src, p2r_dst = g2.edges(etype=("paper", "has", "review"))
    r2p_src, r2p_dst = g2.edges(etype=("review", "about", "paper"))
    p2r_src = p2r_src.detach().cpu().long().numpy()
    p2r_dst = p2r_dst.detach().cpu().long().numpy()
    r2p_src = r2p_src.detach().cpu().long().numpy()
    r2p_dst = r2p_dst.detach().cpu().long().numpy()
    if not np.array_equal(p2r_dst, np.arange(EXPECTED_REVIEWS)) or not np.array_equal(r2p_src, np.arange(EXPECTED_REVIEWS)):
        raise ValueError("base graph edges are not indexed by review order")
    paper_for_review = r2p_dst.astype(np.int64)
    review_ids = np.arange(EXPECTED_REVIEWS, dtype=np.int64)

    data_dict = {
        ("paper", "has", "review"): (p2r_src.astype(np.int64), review_ids),
        ("review", "about", "paper"): (review_ids, paper_for_review),
        ("review", "written_by", "reviewer"): (review_ids, review_to_reviewer),
        ("reviewer", "writes", "review"): (review_to_reviewer, review_ids),
    }
    if args.variant == "full":
        data_dict[("paper", "reviewed_by", "reviewer")] = (paper_for_review, review_to_reviewer)
        data_dict[("reviewer", "reviews", "paper")] = (review_to_reviewer, paper_for_review)

    g = dgl.heterograph(data_dict, num_nodes_dict={
        "paper": EXPECTED_PAPERS,
        "review": EXPECTED_REVIEWS,
        "reviewer": EXPECTED_REVIEWERS,
    }, idtype=torch.int64)

    g.nodes["paper"].data["feat"] = paper_feat
    g.nodes["review"].data["feat"] = review_feat
    g.nodes["reviewer"].data["feat"] = reviewer_feat
    for field in ("label", "train_mask", "val_mask", "test_mask", "row_id"):
        g.nodes["review"].data[field] = g2.nodes["review"].data[field].cpu().clone()

    g.edges[("review", "about", "paper")].data["w"] = torch.ones(EXPECTED_REVIEWS, dtype=torch.float32)
    g.edges[("paper", "has", "review")].data["w"] = torch.ones(EXPECTED_REVIEWS, dtype=torch.float32)

    # Assertions on the final graph before writing.
    expected_edges = 6 if args.variant == "full" else 4
    if len(g.canonical_etypes) != expected_edges:
        raise ValueError("unexpected canonical edge type count {}".format(len(g.canonical_etypes)))
    if args.variant == "nested":
        if ("reviewer", "reviews", "paper") in g.canonical_etypes or ("paper", "reviewed_by", "reviewer") in g.canonical_etypes:
            raise ValueError("nested graph must not have reviewer-paper edges")
    for etype in g.canonical_etypes:
        if g.num_edges(etype) != EXPECTED_REVIEWS:
            raise ValueError("unexpected edge count for {}".format(etype))
    if not torch.equal(g.nodes["reviewer"].data["feat"], g.nodes["review"].data["feat"]):
        raise ValueError("reviewer features differ from corresponding reviews")

    graph_path = out_dir / "graph.bin"
    dgl.save_graphs(str(graph_path), [g])
    graph_sha = sha256_file(graph_path)
    meta = {
        "script": "build_e4_graph.py",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": dataset_name,
        "variant": args.variant,
        "csv": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "base_graph": str(base_path),
        "base_graph_sha256": sha256_file(base_path),
        "feat_npz": str(feat_path),
        "feat_npz_sha256": sha256_file(feat_path),
        "split": "paper",
        "seed": 0,
        "num_papers": EXPECTED_PAPERS,
        "num_reviews": EXPECTED_REVIEWS,
        "num_reviewers": EXPECTED_REVIEWERS,
        "num_nodes": {ntype: int(g.num_nodes(ntype)) for ntype in g.ntypes},
        "num_edges": {str(etype): int(g.num_edges(etype)) for etype in g.canonical_etypes},
        "ntypes": list(g.ntypes),
        "etypes": [str(etype) for etype in g.canonical_etypes],
        "feature": {
            "type": "frozen_M4_TFIDF_plus_consistency",
            "dim": AUG_FEAT_DIM,
            "base_dim": BASE_FEAT_DIM,
            "appended_cols": FEATURE_COLS,
            "base_graph_inherited": True,
            "review_feature_equals_base_plus_extra": True,
            "reviewer_rule": "mean of authored M4 review input vectors",
            "reviewer_equals_review_feature": True,
        },
        "edge_weight": {"source": "ones", "npz": None, "npz_sha256": None},
        "split_sizes": {
            "train_rows": int(g.nodes["review"].data["train_mask"].sum()),
            "val_rows": int(g.nodes["review"].data["val_mask"].sum()),
            "test_rows": int(g.nodes["review"].data["test_mask"].sum()),
        },
        "label_counts": {
            "train": {str(k): int(v) for k, v in zip(*np.unique(labels[g.nodes["review"].data["train_mask"].bool().numpy()], return_counts=True))},
            "val": {str(k): int(v) for k, v in zip(*np.unique(labels[g.nodes["review"].data["val_mask"].bool().numpy()], return_counts=True))},
            "test": {str(k): int(v) for k, v in zip(*np.unique(labels[g.nodes["review"].data["test_mask"].bool().numpy()], return_counts=True))},
        },
        "graph_sha256": graph_sha,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "dgl": dgl.__version__},
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print("saved", graph_path, "bytes", graph_path.stat().st_size)
    print("variant", args.variant, "nodes", meta["num_nodes"], "edges", meta["num_edges"])


if __name__ == "__main__":
    main()
