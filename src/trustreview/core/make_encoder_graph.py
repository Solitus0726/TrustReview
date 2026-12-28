# Replace TF-IDF with a sentence-embedding encoder (all-MiniLM / bge-base / bge-large) as node text features, and build two isomorphic graph types.
# Purpose: encoder ablation for P3/T3.5 (experiment plan §5.3), to answer "does the gain come only from a stronger encoder".
# Graph structure, split, mask, and edge weights must match build_merged_graph.py item by item (the split function is imported directly from there to keep results comparable).
# The only difference is the "feat" of paper/review nodes: TF-IDF 5000-dim → encoder sentence vectors (384/768/1024-dim).
# Protocol: paper = title + " " + abstract; review = review body; normalize_embeddings=True (cosine = dot product).
# Do not build reviewer nodes (consistent with the two-type graph in the main definition).
# Usage (server, working dir ~/trustreview/proj):
#   HF_ENDPOINT=https://hf-mirror.com python make_encoder_graph.py \
#       --csv data/rebu_reviews/dataset0416_rebuttal.csv --model BAAI/bge-large-en-v1.5 \
#       --dataset_name enc_bgelarge --split paper --seed 0 --device cuda:0 \
#       --emb_cache data/enc_cache/bge-large.npz

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch as th

from build_merged_graph import REQUIRED_COLS, git_commit, sha256_file, split_papers, split_rows

ENCODERS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-base": "BAAI/bge-base-en-v1.5",
    "bge-large": "BAAI/bge-large-en-v1.5",
}


def parse_ratios(s):
    parts = [float(x) for x in str(s).replace(" ", "").split(",")]
    if len(parts) != 3 or abs(sum(parts) - 1.0) > 1e-6:
        raise ValueError('--ratios requires three numbers summing to 1, e.g. 0.6,0.2,0.2; actual %r' % s)
    return tuple(parts)


def encode(model_name, texts, device, batch_size, dim_hint=None):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=device)
    X = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                     show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    if dim_hint is not None and X.shape[1] != dim_hint:
        raise ValueError('Dimension mismatch with cache: encoder %d, cache %d' % (X.shape[1], dim_hint))
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--dataset_name", required=True, help='Output to ./data/<dataset_name>/')
    ap.add_argument("--out", default=None, help='Explicit output directory; if given, overrides --dataset_name')
    ap.add_argument("--model", required=True, help='Encoder name (HF name or short name in %s)' % "/".join(ENCODERS))
    ap.add_argument("--split", choices=["paper", "row"], default="paper")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ratios", default="0.70,0.15,0.15", help='Train/validation/test ratio, effective when splitting by paper group')
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--emb_cache", default=None, help='Sentence-vector cache npz; read if it exists, write if it does not (to avoid repeated encoding)')
    args = ap.parse_args()

    model_name = ENCODERS.get(args.model, args.model)
    ratios = parse_ratios(args.ratios)
    out_dir = args.out if args.out is not None else str(Path("data") / args.dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df["Paper_id"].astype(str)
    df["reviewer"] = df["reviewer"].astype(str)
    df["label"] = df["label"].astype(int)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError('CSV missing column: %s' % missing)
    df["_row_id"] = np.arange(len(df))

    paper_ids = sorted(df.Paper_id.unique().tolist())
    paper2nid = {p: i for i, p in enumerate(paper_ids)}
    num_review = len(df)
    df["_review_id"] = np.arange(num_review)
    review_row_id = df["_row_id"].to_numpy()

    p = df["Paper_id"].map(paper2nid).to_numpy()
    r = df["_review_id"].to_numpy()
    g = dgl.heterograph({("paper", "has", "review"): (p, r), ("review", "about", "paper"): (r, p)},
                        num_nodes_dict={"paper": len(paper_ids), "review": num_review}, idtype=th.int64)

    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)
    paper_texts = df.drop_duplicates("Paper_id").set_index("Paper_id").loc[paper_ids, "paper_text"].tolist()
    review_texts = df["review_text"].tolist()

    y = df["label"].to_numpy().astype(np.int64)
    if args.split == "paper":
        tr_p, va_p, te_p = split_papers(paper_ids, args.seed, ratios=ratios)
        train_idx = df.index[df.Paper_id.isin(set(tr_p))].to_numpy()
        val_idx = df.index[df.Paper_id.isin(set(va_p))].to_numpy()
        test_idx = df.index[df.Paper_id.isin(set(te_p))].to_numpy()
        split_manifest = {"train_papers": tr_p, "val_papers": va_p, "test_papers": te_p}
    else:
        train_idx, val_idx, test_idx = split_rows(np.arange(num_review), y, args.seed, ratios=ratios)
        split_manifest = {"train_papers": None, "val_papers": None, "test_papers": None,
                          "note": 'row-level split, paper may cross sides'}

    cache_hit = False
    if args.emb_cache and os.path.exists(args.emb_cache):
        z = np.load(args.emb_cache)
        X_paper, X_review = z["X_paper"].astype(np.float32), z["X_review"].astype(np.float32)
        cache_hit = True
        print('Read sentence vector cache %s: paper %s / review %s' % (args.emb_cache, X_paper.shape, X_review.shape))
    else:
        print('Encoded %d papers / %d reviews, model %s, device %s' % (len(paper_texts), len(review_texts),
                                                                   model_name, args.device))
        X_paper = encode(model_name, paper_texts, args.device, args.batch_size)
        X_review = encode(model_name, review_texts, args.device, args.batch_size)
        if args.emb_cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.emb_cache)), exist_ok=True)
            np.savez_compressed(args.emb_cache, X_paper=X_paper, X_review=X_review)
            print('Write out sentence vector cache %s' % args.emb_cache)
    feat_dim = int(X_paper.shape[1])
    if X_review.shape[1] != feat_dim:
        raise ValueError('paper/review dimensions do not match')

    g.nodes["paper"].data["feat"] = th.from_numpy(X_paper)
    g.nodes["review"].data["feat"] = th.from_numpy(X_review)
    g.nodes["review"].data["label"] = th.from_numpy(y)
    g.nodes["review"].data["row_id"] = th.from_numpy(review_row_id.astype(np.int64))
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        mask = np.zeros(num_review, dtype=np.bool_)
        mask[idx] = True
        g.nodes["review"].data["%s_mask" % name] = th.from_numpy(mask)

    # Edge weights match the main definition: both sides write 1 (the new code path always has "w")
    g.edges[("review", "about", "paper")].data["w"] = th.ones(num_review, dtype=th.float32)
    g.edges[("paper", "has", "review")].data["w"] = th.ones(num_review, dtype=th.float32)

    graph_path = os.path.join(out_dir, "graph.bin")
    dgl.save_graphs(graph_path, [g])

    meta = {
        "script": os.path.basename(__file__),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "csv": os.path.abspath(args.csv),
        "csv_sha256": sha256_file(args.csv),
        "paper_list": None,
        "paper_list_sha256": None,
        "split": args.split,
        "seed": args.seed,
        "ratios": list(ratios),
        "num_papers": len(paper_ids),
        "num_reviews": int(num_review),
        "num_edges": {str(e): int(g.num_edges(e)) for e in g.canonical_etypes},
        "ntypes": list(g.ntypes),
        "etypes": [str(e) for e in g.canonical_etypes],
        "feature": {"type": "sentence_encoder", "model": model_name, "dim": feat_dim,
                    "normalize_embeddings": True, "paper_text": "abstract",
                    "batch_size": args.batch_size, "device": args.device,
                    "emb_cache": os.path.abspath(args.emb_cache) if args.emb_cache else None,
                    "emb_cache_hit": cache_hit},
        "edge_weight": {"source": "ones", "npz": None, "npz_sha256": None},
        "split_sizes": {"train_rows": int(len(train_idx)), "val_rows": int(len(val_idx)),
                        "test_rows": int(len(test_idx)),
                        "train_papers": len(set(df.loc[train_idx, "Paper_id"])),
                        "val_papers": len(set(df.loc[val_idx, "Paper_id"])),
                        "test_papers": len(set(df.loc[test_idx, "Paper_id"]))},
        "label_counts": {"train": {str(k): int(v) for k, v in zip(*np.unique(y[train_idx], return_counts=True))},
                         "val": {str(k): int(v) for k, v in zip(*np.unique(y[val_idx], return_counts=True))},
                         "test": {str(k): int(v) for k, v in zip(*np.unique(y[test_idx], return_counts=True))}},
        "paper_ids": paper_ids,
        "review_row_ids": review_row_id.tolist(),
        "graph_sha256": sha256_file(graph_path),
        "versions": {"python": sys.version.split()[0], "dgl": dgl.__version__, "torch": th.__version__},
        "split_manifest": split_manifest,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print('Write out: %s (%.1f MB)' % (graph_path, os.path.getsize(graph_path) / 1e6))
    print('nodes: paper=%d review=%d; features: %s %d-dim' % (len(paper_ids), num_review, model_name, feat_dim))
    print('Split: %s' % meta["split_sizes"])


if __name__ == "__main__":
    main()
