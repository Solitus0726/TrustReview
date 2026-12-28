#!/usr/bin/env python3
# Build original-review E11 graphs for the two new paper-level training ratios.
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer


RATIOS = {
    "60_20_20": (0.60, 0.20, 0.20),
    "70_15_15": (0.70, 0.15, 0.15),
    "80_10_10": (0.80, 0.10, 0.10),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_masks(df, ratio_key):
    ratios = RATIOS[ratio_key]
    papers = np.array(sorted(df["Paper_id"].astype(str).unique().tolist()))
    rng = np.random.RandomState(0)
    rng.shuffle(papers)
    n = len(papers)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    parts = {
        "train": set(papers[:n_train]),
        "validation": set(papers[n_train:n_train + n_val]),
        "test": set(papers[n_train + n_val:]),
    }
    masks = {name: df["Paper_id"].astype(str).isin(part).to_numpy() for name, part in parts.items()}
    assert sum(m.sum() for m in masks.values()) == len(df)
    assert not (masks["train"] & masks["validation"]).any()
    assert not (masks["train"] & masks["test"]).any()
    assert not (masks["validation"] & masks["test"]).any()
    return masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/workspace/trustreview/src/trustreview/training/main_reference/inputs/dataset0416_rebuttal.csv")
    ap.add_argument("--split", default="/workspace/trustreview/src/trustreview/training/main_reference/inputs/e1_split.csv")
    ap.add_argument("--orig-graph", default="/workspace/trustreview/src/trustreview/training/main_reference/inputs/all_2type_paper_graph.bin")
    ap.add_argument("--e7-code", default="/workspace/trustreview/src/trustreview/analysis/zero_shot_reviewcritique/code")
    ap.add_argument("--out-root", default="/workspace/trustreview/src/trustreview/analysis/sensitivity/original/data/graphs")
    ap.add_argument("--ratios", nargs="+", choices=list(RATIOS), default=["60_20_20", "80_10_10"])
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(args.csv)
    split = pd.read_csv(args.split)
    source["Paper_id"] = source["Paper_id"].astype(str)
    source["label"] = source["label"].astype(int)
    source["title"] = source["title"].fillna("").astype(str)
    source["abstract"] = source["abstract"].fillna("").astype(str)
    source["review"] = source["review"].fillna("").astype(str)
    assert len(source) == len(split) == 13747
    assert source["Paper_id"].str.cat(sep="\x1f") == split["Paper_id"].astype(str).str.cat(sep="\x1f")
    assert np.array_equal(source["label"].to_numpy(), split["label"].to_numpy())
    assert split["row_id"].astype(int).tolist() == list(range(13747))
    g0, _ = dgl.load_graphs(args.orig_graph)
    g0 = g0[0]
    assert list(g0.ntypes) == ["paper", "review"]
    assert g0.num_nodes("paper") == 2896 and g0.num_nodes("review") == 13747
    assert np.array_equal(g0.nodes["review"].data["row_id"].numpy(), np.arange(13747))
    assert np.array_equal(g0.nodes["review"].data["label"].numpy(), source["label"].to_numpy())

    sys.path.insert(0, args.e7_code)
    from e7_features import FeatureSpace, text_fields

    columns = ("z", "gap_q1", "halfsim_q1", "gap_q3", "halfsim_q3")
    source["_paper_text"] = source["title"] + " " + source["abstract"]
    r2p = g0.edges(etype=("review", "about", "paper"))[1].numpy().astype(np.int64)
    src_paper_ids = np.empty(2896, dtype=object)
    for i, paper_id in enumerate(source["Paper_id"]):
        j = int(r2p[i])
        if src_paper_ids[j] is None:
            src_paper_ids[j] = paper_id
        else:
            assert src_paper_ids[j] == paper_id
    assert all(x is not None for x in src_paper_ids)
    unique_paper_text = source.drop_duplicates("Paper_id").set_index("Paper_id")["_paper_text"]
    p2r_src = g0.edges(etype=("paper", "has", "review"))[0].numpy().astype(np.int64)
    review_ids = g0.edges(etype=("paper", "has", "review"))[1].numpy().astype(np.int64)
    assert np.array_equal(review_ids, np.arange(13747))

    for ratio in args.ratios:
        t0 = time.time()
        masks = split_masks(source, ratio)
        fit_idx = np.flatnonzero(masks["train"])
        fs, corpus = FeatureSpace.fit_original(source, fit_idx)
        tfeat = fs.compute(source, corpus)
        graph_vec = TfidfVectorizer(max_features=5000, min_df=2, ngram_range=(1, 2), stop_words="english")
        paper_text, review_text = text_fields(source)
        graph_vec.fit(
            [x for x, m in zip(paper_text, masks["train"]) if m]
            + [x for x, m in zip(review_text, masks["train"]) if m]
        )
        assert len(graph_vec.vocabulary_) == 5000
        xp = graph_vec.transform(unique_paper_text.loc[src_paper_ids].tolist()).toarray().astype(np.float32)
        xr = graph_vec.transform(review_text).toarray().astype(np.float32)
        features = np.stack([tfeat[name] for name in columns], axis=1).astype(np.float32)
        xr = np.concatenate([xr, features], axis=1).astype(np.float32)
        assert xp.shape == (2896, 5000) and xr.shape == (13747, 5005)
        assert np.isfinite(xp).all() and np.isfinite(xr).all()
        g = dgl.heterograph(
            {
                ("paper", "has", "review"): (p2r_src, review_ids),
                ("review", "about", "paper"): (np.arange(13747), r2p),
            },
            num_nodes_dict={"paper": 2896, "review": 13747},
            idtype=torch.int64,
        )
        g.nodes["paper"].data["feat"] = torch.from_numpy(xp).float()
        g.nodes["review"].data["feat"] = torch.from_numpy(xr).float()
        g.nodes["review"].data["label"] = torch.from_numpy(source["label"].to_numpy(dtype=np.int64)).long()
        g.nodes["review"].data["row_id"] = torch.arange(13747, dtype=torch.int64)
        for name, col in [("train_mask", "train"), ("val_mask", "validation"), ("test_mask", "test")]:
            g.nodes["review"].data[name] = torch.from_numpy(masks[col].astype(bool))
        for etype in [("paper", "has", "review"), ("review", "about", "paper")]:
            g.edges[etype].data["w"] = torch.ones(g.num_edges(etype), dtype=torch.float32)
        out_dir = out_root / f"ratio_{ratio}" / "original"
        out_dir.mkdir(parents=True, exist_ok=True)
        dgl.save_graphs(str(out_dir / "graph.bin"), [g])
        review_count = {name: int(masks[name].sum()) for name in ["train", "validation", "test"]}
        paper_count = {name: int(source.loc[masks[name], "Paper_id"].nunique()) for name in ["train", "validation", "test"]}
        meta = {
            "context": f"original_ratio_{ratio}", "ratio": ratio, "ratio_tuple": list(RATIOS[ratio]),
            "source_graph": args.orig_graph, "source_graph_sha256": sha256_file(args.orig_graph),
            "csv_sha256": sha256_file(args.csv), "split_method": "sorted_papers_sha_shuffle_seed0_changed_cutpoints",
            "fit_indices_kind": "original_train_rows_only", "fit": fs.fit_summary,
            "graph_tfidf_vocab_size": int(len(graph_vec.vocabulary_)),
            "graph_tfidf_params": {"max_features": 5000, "min_df": 2, "ngram_range": [1, 2], "stop_words": "english"},
            "masks": review_count, "paper_counts": paper_count,
            "positive_counts": {name: int(source.loc[masks[name], "label"].sum()) for name in ["train", "validation", "test"]},
            "n_papers": 2896, "n_reviews": 13747, "graph_sha256": sha256_file(out_dir / "graph.bin"),
            "target_order": list(range(13747)), "target_node_base": 0,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("RATIO_GRAPH_SAVED", ratio, review_count, paper_count, "seconds", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
