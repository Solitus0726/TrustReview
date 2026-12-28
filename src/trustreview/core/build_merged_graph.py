"""Build the merged two-type node graph (paper + review) for edge-weight experiments.

Differences from build_dgl_for_mecch.py (change list in experiment_plan.md §4.7):
  1. Do not build reviewer nodes, nor the four edges review<->reviewer, paper<->reviewer; do not keep self-loops.
  2. Support paper-grouped split (--split paper, default) and row-level split (--split row, reproduces historical convention).
  3. TF-IDF by default fits only on training-side text (--tfidf_fit train), test side only transforms;
     --tfidf_fit all reproduces the old script's full-fit convention (used for P0).
  4. Edge weights can be attached: --edge_weight_npz gives each review's w(r->p), written into the ("review","about","paper") edge feature
     "w"; ("paper","has","review")'s "w" is always 1. When not passed, both sides write 1, ensuring the new code path always has "w".
  5. meta.json records the split list, row-number mapping, CSV and artifact hashes, for review.

Usage (working directory is this directory):
  python build_merged_graph.py --csv <read-only CSV path> --dataset_name small400       --paper_list ../results/small400-sample.txt --split paper --seed 0
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch as th
from sklearn.feature_extraction.text import TfidfVectorizer

REQUIRED_COLS = ["Paper_id", "title", "abstract", "reviewer", "review", "label", "source"]


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


HEAD_NUM = re.compile(r"^[\d.]+\s*")
DROP_HEAD = re.compile(r"^(references|bibliography|acknowledg|appendix|supplement)")
ABSTRACT_HEAD = re.compile(r"^abstract\b")


def load_body_text(path):
    # Paper body: concatenate sections in original order, dropping sections whose titles match abstract/references/bibliography/acknowledg/appendix/supplement
    # Matches the body-text rules in code/paper_text_probe.py (same rule set, to avoid drift between the two places)
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        parts = []
        for sec in rec.get("sections", []):
            norm = HEAD_NUM.sub("", str(sec.get("title", "")).strip()).strip().lower()
            if ABSTRACT_HEAD.match(norm) or DROP_HEAD.match(norm):
                continue
            text = str(sec.get("text", "")).strip()
            if text:
                parts.append(text)
        if parts:
            out[rec["paper_id"]] = " ".join(parts)
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def split_papers(paper_ids, seed, ratios=(0.70, 0.15, 0.15)):
    papers = np.array(sorted(paper_ids))
    rng = np.random.RandomState(seed)
    rng.shuffle(papers)
    n = len(papers)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    return papers[:n_train].tolist(), papers[n_train:n_train + n_val].tolist(), papers[n_train + n_val:].tolist()


def split_rows(idx, y, seed, ratios=(0.70, 0.15, 0.15)):
    from sklearn.model_selection import train_test_split
    train_idx, temp_idx = train_test_split(idx, test_size=(1.0 - ratios[0]), random_state=seed, stratify=y)
    val_frac_in_temp = ratios[1] / (ratios[1] + ratios[2])
    val_idx, test_idx = train_test_split(temp_idx, test_size=(1.0 - val_frac_in_temp), random_state=seed,
                                         stratify=y[temp_idx])
    return train_idx, val_idx, test_idx


def parse_ratios(s):
    parts = [float(x) for x in str(s).replace(" ", "").split(",")]
    if len(parts) != 3 or abs(sum(parts) - 1.0) > 1e-6:
        raise ValueError('--ratios requires three numbers summing to 1, e.g. 0.6,0.2,0.2; actual %r' % s)
    return tuple(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--dataset_name", default="small400", help='Output to ./data/<dataset_name>/')
    ap.add_argument("--out", default=None, help='Explicit output directory; if given, overrides --dataset_name')
    ap.add_argument("--paper_list", default=None, help='Paper id list (one per line); if given, keep only all rows of these papers')
    ap.add_argument("--row_list", default=None,
                    help='CSV row number list (one per line, taken from the row order of the unfiltered CSV). If given, keep only these rows—'
                         'for scenarios like "retrain on a matched subset" that split subsets by row. Note: when given, the split is still by'
                         'Count using the full-corpus paper list from the unfiltered CSV (same split as the main graph); otherwise recomputing within the subset shifts and loses comparability')
    ap.add_argument("--split", choices=["paper", "row"], default="paper",
                    help='paper=split grouped by paper (main convention); row=row-level split (historical convention)')
    ap.add_argument("--ratios", default="0.70,0.15,0.15",
                    help='Train/validation/test ratio (default main protocol 0.70,0.15,0.15); blocks with changed splits cannot be compared side by side with the main table')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side_json", default=None,
                    help='External side assignment: JSON of {paper_id: train|val|test}. If given, **overrides** --split/--seed/--ratios,'
                         "For P6's 5-fold, source-grouped split, paired OOF; must cover all papers in the corpus, error out if any is missing (do not silently drop papers)")
    ap.add_argument("--max_features", type=int, default=5000)
    ap.add_argument("--min_df", type=int, default=2)
    ap.add_argument("--tfidf_fit", choices=["train", "all", "all_unique"], default="train",
                    help='train=fit using only training rows (main protocol); all=fit using all rows (paper text repeated per row);'
                         "all_unique = fitting corpus aligned item-by-item with build_dgl_for_mecch.py (each paper's text once, in order of first appearance)")
    ap.add_argument("--paper_text", choices=["abstract", "fulltext"], default="abstract",
                    help='Paper-side text: abstract=title+abstract (default, consistent with existing figures); fulltext=also concatenate body sections (requires --sections)')
    ap.add_argument("--sections", default=None, help='Section JSONL, required when --paper_text fulltext')
    ap.add_argument("--edge_weight_npz", default=None, help='npz containing two arrays, row_id and w; w aligned to CSV row numbers')
    args = ap.parse_args()

    out_dir = args.out if args.out is not None else str(Path("data") / args.dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df["Paper_id"].astype(str)
    df["reviewer"] = df["reviewer"].astype(str)
    df["label"] = df["label"].astype(int)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError('CSV missing column: {}'.format(missing))
    df["_row_id"] = np.arange(len(df))

    paper_list_sha = None
    if args.paper_list:
        with open(args.paper_list, encoding="utf-8") as f:
            wanted = [ln.strip() for ln in f if ln.strip()]
        paper_list_sha = sha256_file(args.paper_list)
        unknown = sorted(set(wanted) - set(df.Paper_id.unique()))
        if unknown:
            raise ValueError('{} papers in the list are not in the CSV, e.g. {}'.format(len(unknown), unknown[:3]))
        df = df[df.Paper_id.isin(wanted)].reset_index(drop=True)

    # --row_list: subset by CSV row number. Splits are still computed from the full unfiltered CSV paper list,
    # The subset cut this way shares the same train/val/test as the main graph, so it is comparable; recomputing the split inside the subset would shift everything.
    split_universe = sorted(df.Paper_id.unique().tolist())
    n_rows_total = len(df)
    row_list_sha = None
    if args.row_list:
        with open(args.row_list, encoding="utf-8") as f:
            want_rows = sorted({int(ln.strip()) for ln in f if ln.strip()})
        row_list_sha = sha256_file(args.row_list)
        unknown = [i for i in want_rows if i < 0 or i >= n_rows_total]
        if unknown:
            raise ValueError('row_list has {} out-of-range row numbers, e.g. {}'.format(len(unknown), unknown[:5]))
        df = df[df["_row_id"].isin(want_rows)].reset_index(drop=True)

    # Nodes: separate id sets for papers and reviews; review ids use row order within the subset, and the original CSV row number is kept for checking
    paper_ids = sorted(df.Paper_id.unique().tolist())
    paper2nid = {p: i for i, p in enumerate(paper_ids)}
    num_review = len(df)
    df["_review_id"] = np.arange(num_review)
    review_row_id = df["_row_id"].to_numpy()

    p = df["Paper_id"].map(paper2nid).to_numpy()
    r = df["_review_id"].to_numpy()
    data_dict = {
        ("paper", "has", "review"): (p, r),
        ("review", "about", "paper"): (r, p),
    }
    g = dgl.heterograph(data_dict, num_nodes_dict={"paper": len(paper_ids), "review": num_review},
                        idtype=th.int64)

    # Features: paper = title + abstract (default) or plus body sections; review = review body text; both share one 5000-dim TF-IDF space
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)

    n_paper_with_body = None
    if args.paper_text == "fulltext":
        if not args.sections:
            raise ValueError('--paper_text fulltext requires --sections to specify the section file')
        body = load_body_text(args.sections)
        base_by_paper = df.drop_duplicates("Paper_id").set_index("Paper_id")["paper_text"].to_dict()
        full_by_paper = {pid: (txt + " " + body[pid]).strip() if body.get(pid) else txt
                         for pid, txt in base_by_paper.items()}
        df["paper_text"] = df.Paper_id.map(full_by_paper)
        n_paper_with_body = int(sum(1 for pid in base_by_paper if body.get(pid)))
        print('Paper-side full text: {} papers have body text out of {} papers, the rest fall back to title+abstract'.format(
            len(base_by_paper), n_paper_with_body))

    y = df["label"].to_numpy().astype(np.int64)
    ratios = parse_ratios(args.ratios)
    side_json_info = None
    if args.side_json:
        # External side assignment (P6's 5-fold / source grouping / paired OOF): covers --split/--seed/--ratios.
        # Must cover all papers in the corpus: error if any is missing, to avoid silently dropping papers from the split and distorting the "change the split" comparison.
        with open(args.side_json, encoding="utf-8") as fh:
            side_of = json.load(fh)
        missing = [p for p in split_universe if p not in side_of]
        if missing:
            raise SystemExit('--side_json does not cover %d papers, e.g. %s' % (len(missing), missing[:3]))
        bad = sorted(set(side_of.values()) - {"train", "val", "test", "unused"})
        if bad:
            raise SystemExit('--side_json contains an invalid side %s (only train/val/test/unused allowed)' % bad)
        tr_set = {p for p in split_universe if side_of[p] == "train"}
        va_set = {p for p in split_universe if side_of[p] == "val"}
        te_set = {p for p in split_universe if side_of[p] == "test"}
        uns_set = {p for p in split_universe if side_of[p] == "unused"}
        train_idx = df.index[df.Paper_id.isin(tr_set)].to_numpy()
        val_idx = df.index[df.Paper_id.isin(va_set)].to_numpy()
        test_idx = df.index[df.Paper_id.isin(te_set)].to_numpy()
        tr_p = [p for p in split_universe if side_of[p] == "train"]
        va_p = [p for p in split_universe if side_of[p] == "val"]
        te_p = [p for p in split_universe if side_of[p] == "test"]
        uns_p = [p for p in split_universe if side_of[p] == "unused"]
        split_manifest = {"train_papers": tr_p, "val_papers": va_p, "test_papers": te_p,
                          "unused_papers": uns_p}
        side_json_info = {"path": os.path.abspath(args.side_json), "sha256": sha256_file(args.side_json),
                          "n_papers": len(side_of),
                          "n_papers_train": len(tr_p), "n_papers_val": len(va_p),
                          "n_papers_test": len(te_p), "n_papers_unused": len(uns_p)}
        print('External side assignment: papers %d/%d/%d (train/val/test)%s, from %s'
              % (len(tr_p), len(va_p), len(te_p),
                 ('; there are also unused %d papers (not included on either side)' % len(uns_p)) if uns_p else "",
                 os.path.basename(args.side_json)))
    elif args.split == "paper":
        tr_p, va_p, te_p = split_papers(split_universe, args.seed, ratios=ratios)
        tr_set, va_set, te_set = set(tr_p), set(va_p), set(te_p)
        train_idx = df.index[df.Paper_id.isin(tr_set)].to_numpy()
        val_idx = df.index[df.Paper_id.isin(va_set)].to_numpy()
        test_idx = df.index[df.Paper_id.isin(te_set)].to_numpy()
        split_manifest = {"train_papers": tr_p, "val_papers": va_p, "test_papers": te_p}
    else:
        train_idx, val_idx, test_idx = split_rows(np.arange(num_review), y, args.seed, ratios=ratios)
        split_manifest = {"train_papers": None, "val_papers": None, "test_papers": None,
                          "note": 'row-level split, paper may cross sides'}

    if args.tfidf_fit == "train":
        fit_texts = df.loc[train_idx, "paper_text"].tolist() + df.loc[train_idx, "review_text"].tolist()
        fit_scope = "train_rows_only"
    elif args.tfidf_fit == "all_unique":
        # Aligned item by item with the fitting corpus of build_dgl_for_mecch.py: paper text in "first-appearance order, once per paper",
        # Then concatenate all review text. Used for the control that removes only reviewer nodes and otherwise replicates the historical setup exactly.
        first_seen = list(dict.fromkeys(df["Paper_id"].tolist()))
        paper_first = df.drop_duplicates("Paper_id").set_index("Paper_id").loc[first_seen, "paper_text"].tolist()
        fit_texts = paper_first + df["review_text"].tolist()
        fit_scope = "all_rows_paper_unique"
    else:
        fit_texts = df["paper_text"].tolist() + df["review_text"].tolist()
        fit_scope = "all_rows"

    vec = TfidfVectorizer(max_features=args.max_features, min_df=args.min_df, ngram_range=(1, 2),
                          stop_words="english")
    vec.fit(fit_texts)
    X_paper = vec.transform(df.drop_duplicates("Paper_id").set_index("Paper_id").loc[paper_ids,
                                                                                     "paper_text"]).astype(
        np.float32).toarray()
    X_review = vec.transform(df["review_text"]).astype(np.float32).toarray()
    feat_dim = X_paper.shape[1]

    g.nodes["paper"].data["feat"] = th.from_numpy(X_paper)
    g.nodes["review"].data["feat"] = th.from_numpy(X_review)
    g.nodes["review"].data["label"] = th.from_numpy(y)
    g.nodes["review"].data["row_id"] = th.from_numpy(review_row_id.astype(np.int64))

    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        mask = np.zeros(num_review, dtype=np.bool_)
        mask[idx] = True
        g.nodes["review"].data["{}_mask".format(name)] = th.from_numpy(mask)

    # Edge weights: review->paper uses w(r->p), paper->review is always 1
    weight_meta = {"source": "ones", "npz": None, "npz_sha256": None}
    w_rp = np.ones(num_review, dtype=np.float32)
    if args.edge_weight_npz:
        z = np.load(args.edge_weight_npz)
        if "row_id" not in z or "w" not in z:
            raise ValueError('npz must contain the two arrays row_id and w, actually has {}'.format(list(z.keys())))
        npz_row_id = z["row_id"].astype(np.int64)
        npz_w = z["w"].astype(np.float32)
        if npz_row_id.shape != npz_w.shape:
            raise ValueError('npz row_id and w shapes do not match')
        lookup = dict(zip(npz_row_id.tolist(), npz_w.tolist()))
        missing_rows = [int(x) for x in review_row_id if int(x) not in lookup]
        if missing_rows:
            raise ValueError('npz is missing weights for {} rows, e.g. {}'.format(len(missing_rows), missing_rows[:5]))
        w_rp = np.array([lookup[int(x)] for x in review_row_id], dtype=np.float32)
        weight_meta = {"source": "npz", "npz": os.path.abspath(args.edge_weight_npz),
                       "npz_sha256": sha256_file(args.edge_weight_npz),
                       "w_mean": float(w_rp.mean()), "w_std": float(w_rp.std()),
                       "w_min": float(w_rp.min()), "w_max": float(w_rp.max())}

    g.edges[("review", "about", "paper")].data["w"] = th.from_numpy(w_rp)
    g.edges[("paper", "has", "review")].data["w"] = th.ones(num_review, dtype=th.float32)

    graph_path = os.path.join(out_dir, "graph.bin")
    dgl.save_graphs(graph_path, [g])

    meta = {
        "script": os.path.basename(__file__),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "csv": os.path.abspath(args.csv),
        "csv_sha256": sha256_file(args.csv),
        "paper_list": os.path.abspath(args.paper_list) if args.paper_list else None,
        "paper_list_sha256": paper_list_sha,
        "row_list": os.path.abspath(args.row_list) if args.row_list else None,
        "row_list_sha256": row_list_sha,
        "n_rows_total_csv": n_rows_total,
        "split": args.split,
        "seed": args.seed,
        "ratios": list(ratios),
        "side_json": side_json_info,
        "num_papers": len(paper_ids),
        "num_reviews": int(num_review),
        "num_edges": {str(e): int(g.num_edges(e)) for e in g.canonical_etypes},
        "ntypes": list(g.ntypes),
        "etypes": [str(e) for e in g.canonical_etypes],
        "feature": {"type": "tfidf", "max_features": args.max_features, "min_df": args.min_df,
                    "ngram_range": [1, 2], "stop_words": "english", "fit_scope": fit_scope,
                    "paper_text": args.paper_text,
                    "sections": os.path.abspath(args.sections) if args.sections else None,
                    "papers_with_body": n_paper_with_body,
                    "vocab_size": int(len(vec.vocabulary_)), "dim": int(feat_dim)},
        "edge_weight": weight_meta,
        "split_sizes": {"train_rows": int(len(train_idx)), "val_rows": int(len(val_idx)),
                        "test_rows": int(len(test_idx)),
                        "train_papers": len(set(df.loc[train_idx, "Paper_id"])),
                        "val_papers": len(set(df.loc[val_idx, "Paper_id"])),
                        "test_papers": len(set(df.loc[test_idx, "Paper_id"]))},
        "label_counts": {"train": {str(k): int(v) for k, v in
                                   zip(*np.unique(y[train_idx], return_counts=True))},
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

    print('Write out: {} ({:.1f} MB)'.format(graph_path, os.path.getsize(graph_path) / 1e6))
    print('nodes: paper={} review={}; edges: {}'.format(len(paper_ids), num_review, meta["num_edges"]))
    print('Split: {}'.format(meta["split_sizes"]))
    print('features: {} dims (fit={}); edge weights: {}'.format(feat_dim, fit_scope, weight_meta["source"]))


if __name__ == "__main__":
    main()
