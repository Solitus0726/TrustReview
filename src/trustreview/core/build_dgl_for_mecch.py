import os, json, argparse, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import dgl
import dgl.function as fn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
SEED        = 0

REQUIRED_COLS = ["Paper_id", "title", "abstract", "reviewer", "review", "label"]

def stable_unique_list(values):
    seen = set()
    out = []
    for v in values:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def split_papers(paper_ids, seed, ratios=(0.70, 0.15, 0.15)):
    # Row-by-row isomorphic with build_merged_graph.py, ensuring the two-type node graph and the three-type node graph use the same paper grouping
    papers = np.array(sorted(paper_ids))
    rng = np.random.RandomState(seed)
    rng.shuffle(papers)
    n = len(papers)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    return papers[:n_train].tolist(), papers[n_train:n_train + n_val].tolist(), papers[n_train + n_val:].tolist()

def main(csv_path: str, out_dir: str, max_features: int = 5000, min_df: int = 2, paper_list: str = None,
         split: str = "row", seed: int = SEED, tfidf_fit: str = "all"):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}\nFound: {list(df.columns)}")

    # normalize types
    df["Paper_id"] = df["Paper_id"].astype(str)
    df["reviewer"] = df["reviewer"].astype(str)
    df["label"] = df["label"].astype(int)
    if set(df["label"].unique()) - {0, 1}:
        raise ValueError(f"label must be 0/1. got: {sorted(df['label'].unique())}")

    # Paper list filtering (no filtering by default, keeping the historical definition): used to reproduce the three node-type graphs on the 400-paper subset
    paper_list_sha = None
    if paper_list:
        with open(paper_list, encoding="utf-8") as f:
            wanted = [ln.strip() for ln in f if ln.strip()]
        paper_list_sha = sha256_file(paper_list)
        unknown = sorted(set(wanted) - set(df["Paper_id"].unique()))
        if unknown:
            raise ValueError(f"The list contains {len(unknown)} not in the CSV, for example {unknown[:3]}")
        df = df[df.Paper_id.isin(wanted)].reset_index(drop=True)

    # each row = one review node
    num_review = len(df)
    df["_review_id"] = np.arange(num_review).astype(str)

    paper_ids = stable_unique_list(df["Paper_id"].tolist())
    reviewer_ids = stable_unique_list(df["reviewer"].tolist())
    review_ids = df["_review_id"].tolist()

    paper2nid = {pid:i for i,pid in enumerate(paper_ids)}
    reviewer2nid = {rid:i for i,rid in enumerate(reviewer_ids)}
    review2nid = {vid:i for i,vid in enumerate(review_ids)}

    # edges (row-wise)
    p = df["Paper_id"].map(paper2nid).to_numpy()
    r = df["_review_id"].map(review2nid).to_numpy()
    u = df["reviewer"].map(reviewer2nid).to_numpy()

    data_dict = {
        ("paper","has","review"): (p, r),
        ("review","about","paper"): (r, p),
        ("review","written_by","reviewer"): (r, u),
        ("reviewer","writes","review"): (u, r),
        ("paper","reviewed_by","reviewer"): (p, u),
        ("reviewer","reviews","paper"): (u, p),
    }

    num_nodes = {"paper": len(paper_ids), "review": len(review_ids), "reviewer": len(reviewer_ids)}
    g = dgl.heterograph(data_dict, num_nodes_dict=num_nodes, idtype=torch.int64)

    # ---- features: one shared TFIDF space for paper/review ----
    paper_text_df = df[["Paper_id","title","abstract"]].drop_duplicates("Paper_id")
    paper_text_df["text"] = paper_text_df["title"].fillna("").astype(str) + " " + paper_text_df["abstract"].fillna("").astype(str)
    paper_text_map = dict(zip(paper_text_df["Paper_id"].astype(str), paper_text_df["text"]))

    paper_corpus = [paper_text_map.get(pid, "") for pid in paper_ids]
    review_corpus = df["review"].fillna("").astype(str).tolist()

    # ---- labels + masks on review nodes (set the split first: TF-IDF for the train protocol must be fit on training-side text)----
    y = df["label"].to_numpy().astype(np.int64)
    g.nodes["review"].data["label"] = torch.from_numpy(y)

    idx = np.arange(num_review)
    if split == "paper":
        # Split by paper group: papers do not cross sides, removing the transfer benefit of "other reviews of the same paper appearing in the training set"
        tr_p, va_p, te_p = split_papers(paper_ids, seed)
        pid = df["Paper_id"].to_numpy()
        train_idx = np.where(np.isin(pid, tr_p))[0]
        val_idx = np.where(np.isin(pid, va_p))[0]
        test_idx = np.where(np.isin(pid, te_p))[0]
    else:
        train_idx, temp_idx = train_test_split(idx, test_size=(1.0-TRAIN_RATIO), random_state=seed, stratify=y)
        val_frac_in_temp = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
        val_idx, test_idx = train_test_split(temp_idx, test_size=(1.0-val_frac_in_temp), random_state=seed, stratify=y[temp_idx])

    vec = TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        ngram_range=(1,2),
        stop_words="english"
    )
    if tfidf_fit == "train":
        # Same rule as the main figure (build_merged_graph.py --tfidf_fit train): fit using only training-side papers and training-side reviews
        train_paper_set = set(df.loc[train_idx, "Paper_id"].astype(str))
        fit_texts = [paper_text_map.get(p, "") for p in paper_ids if p in train_paper_set] \
            + df.loc[train_idx, "review"].fillna("").astype(str).tolist()
        fit_scope = "train_rows_only"
    else:
        fit_texts = paper_corpus + review_corpus
        fit_scope = "all_rows"
    vec.fit(fit_texts)
    X_all = vec.transform(paper_corpus + review_corpus).astype(np.float32).toarray()
    D = X_all.shape[1]
    X_paper = X_all[:len(paper_ids)]
    X_review = X_all[len(paper_ids):]

    g.nodes["paper"].data["feat"] = torch.from_numpy(X_paper)
    g.nodes["review"].data["feat"] = torch.from_numpy(X_review)

    # reviewer feat = mean(review feat) over (review -> reviewer)
    g.nodes["reviewer"].data["feat"] = torch.zeros((len(reviewer_ids), D), dtype=torch.float32)
    g.update_all(fn.copy_u("feat","m"), fn.mean("m","feat"), etype=("review","written_by","reviewer"))

    train_mask = np.zeros(num_review, dtype=np.bool_); train_mask[train_idx] = True
    val_mask   = np.zeros(num_review, dtype=np.bool_); val_mask[val_idx] = True
    test_mask  = np.zeros(num_review, dtype=np.bool_); test_mask[test_idx] = True

    g.nodes["review"].data["train_mask"] = torch.from_numpy(train_mask)
    g.nodes["review"].data["val_mask"]   = torch.from_numpy(val_mask)
    g.nodes["review"].data["test_mask"]  = torch.from_numpy(test_mask)

    # ---- save ----
    out_graph = os.path.join(out_dir, "graph.bin")
    dgl.save_graphs(out_graph, [g])

    meta = {
        "script": os.path.basename(__file__),
        "csv": csv_path,
        "csv_sha256": sha256_file(csv_path),
        "paper_list": paper_list,
        "paper_list_sha256": paper_list_sha,
        "split": split,
        "num_nodes": {k:int(v) for k,v in num_nodes.items()},
        "edge_types": [str(e) for e in g.canonical_etypes],
        "feat_dims": {"paper": int(D), "review": int(D), "reviewer": int(D)},
        "feature": {"type": "tfidf", "max_features": max_features, "min_df": min_df, "ngram_range": [1, 2],
                    "stop_words": "english", "fit_scope": fit_scope, "dim": int(D)},
        "classes": 2,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "seed": seed,
        "split_sizes": {"train_rows": int(len(train_idx)), "val_rows": int(len(val_idx)),
                        "test_rows": int(len(test_idx)),
                        "train_papers": int(len(set(df.loc[train_idx, "Paper_id"]))),
                        "val_papers": int(len(set(df.loc[val_idx, "Paper_id"]))),
                        "test_papers": int(len(set(df.loc[test_idx, "Paper_id"])))},
        "label_counts": {"train": {str(k): int(v) for k, v in zip(*np.unique(y[train_idx], return_counts=True))},
                         "val": {str(k): int(v) for k, v in zip(*np.unique(y[val_idx], return_counts=True))},
                         "test": {str(k): int(v) for k, v in zip(*np.unique(y[test_idx], return_counts=True))}},
        "paper_split_manifest": ({"train_papers": tr_p, "val_papers": va_p, "test_papers": te_p}
                                 if split == "paper" else None),
        "note": "paper feat=TFIDF(title+abstract), review feat=TFIDF(review), reviewer feat=mean(review feat)."
    }
    json.dump(meta, open(os.path.join(out_dir,"meta.json"),"w",encoding="utf-8"), indent=2)

    print("Saved dataset to:", out_dir)
    print("Graph file:", out_graph)
    print("Meta file :", os.path.join(out_dir,"meta.json"))
    print("Graph summary:", g)
    print("Feat dims:", meta["feat_dims"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True)
    ap.add_argument("--dataset_name", type=str,
                    help="dataset directory name under ./data, e.g. myreviews_v2")
    ap.add_argument("--out", type=str,
                    help="explicit output directory; overrides --dataset_name when provided")
    ap.add_argument("--max_features", type=int, default=5000)
    ap.add_argument("--min_df", type=int, default=2)
    ap.add_argument("--paper_list", type=str, default=None, help='Paper id list (one per line); if given, keep only the rows of these papers')
    ap.add_argument("--split", type=str, default="row", choices=["row", "paper"],
                    help='row=historical row-level split (default); paper=split grouped by paper, split algorithm consistent with build_merged_graph.py')
    ap.add_argument("--seed", type=int, default=SEED, help='Split random seed (default 0, consistent with main figure)')
    ap.add_argument("--tfidf_fit", type=str, default="all", choices=["train", "all"],
                    help='TF-IDF fitting scope: all=full corpus (historical definition); train=only training-side papers and reviews (same definition as main figure)')
    args = ap.parse_args()

    if args.out is not None:
        out_dir = args.out
    else:
        dataset_name = args.dataset_name or "myreviews"
        out_dir = str(Path("data") / dataset_name)

    main(args.csv, out_dir, max_features=args.max_features, min_df=args.min_df,
         paper_list=args.paper_list, split=args.split, seed=args.seed, tfidf_fit=args.tfidf_fit)
