#!/usr/bin/env python3
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from e7_features import FeatureSpace, text_fields


E7_ROOT = Path(__file__).resolve().parents[1]
TZ = timezone(timedelta(hours=8))
FEATURE_COLS = ["z", "gap_q1", "halfsim_q1", "gap_q3", "halfsim_q3"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(E7_ROOT / "results" / "E7_external_manifest.csv"))
    ap.add_argument("--texts", default=str(E7_ROOT / "work" / "E7_external_texts.jsonl"))
    ap.add_argument("--original-csv", default="/workspace/trustreview/src/trustreview/training/main_reference/inputs/dataset0416_rebuttal.csv")
    ap.add_argument("--original-split", default="/workspace/trustreview/src/trustreview/training/main_reference/inputs/e1_split.csv")
    ap.add_argument("--out-dir", default=str(E7_ROOT / "results"))
    ap.add_argument("--work-dir", default=str(E7_ROOT / "work"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    work = Path(args.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.manifest)
    text_rows = [json.loads(line) for line in Path(args.texts).read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = pd.DataFrame(text_rows)
    if len(manifest) != 380 or len(texts) != 380:
        raise ValueError("expected 380 external reviews")
    df = manifest.merge(texts[["review_uid", "title", "abstract", "review_text"]], on="review_uid", how="left",
                        validate="one_to_one", suffixes=("", "_text"))
    if df["abstract"].isna().any() or df["review_text"].isna().any():
        raise ValueError("external text join missing")
    if not (df["title"] == df["title_text"]).all():
        raise ValueError("external title mismatch between manifest and texts")
    df = df.rename(columns={"paper_uid": "Paper_id", "review_text": "review", "expert_label": "label"})
    df["Paper_id"] = df["Paper_id"].astype(str)
    df["label"] = df["label"].astype(int)
    if len(df) != 380 or df.Paper_id.nunique() != 100:
        raise ValueError("external node counts")

    orig = pd.read_csv(args.original_csv)
    orig["Paper_id"] = orig["Paper_id"].astype(str)
    orig["label"] = orig["label"].astype(int)
    sp = pd.read_csv(args.original_split)
    train_idx = np.flatnonzero(sp["split"].eq("train").to_numpy())

    print("EXTERNAL_FEATURES_FIT_START", flush=True)
    feature_space, _ = FeatureSpace.fit_original(orig, train_idx)
    ext_features = feature_space.compute(df)
    for col in FEATURE_COLS:
        df[col] = ext_features[col]
    print("EXTERNAL_FEATURES_DONE", json.dumps(feature_space.fit_summary), flush=True)

    orig_paper_text, orig_review_text = text_fields(orig)
    orig_for_vec = orig.copy()
    orig_for_vec["paper_text"] = orig_paper_text
    orig_for_vec["review_text"] = orig_review_text
    graph_vec = TfidfVectorizer(max_features=5000, min_df=2, ngram_range=(1, 2), stop_words="english")
    graph_fit_texts = orig_for_vec.loc[train_idx, "paper_text"].tolist() + orig_for_vec.loc[train_idx, "review_text"].tolist()
    graph_vec.fit(graph_fit_texts)
    if len(graph_vec.vocabulary_) != 5000:
        raise ValueError("graph TF-IDF vocabulary is not 5000")

    ext_paper_text, ext_review_text = text_fields(df)
    df["paper_text"] = ext_paper_text
    df["review_text"] = ext_review_text
    paper_ids = sorted(df.Paper_id.unique().tolist())
    paper_text_by_id = df.drop_duplicates("Paper_id").set_index("Paper_id")["paper_text"]
    X_paper = graph_vec.transform(paper_text_by_id.loc[paper_ids]).astype(np.float32).toarray()
    X_review = graph_vec.transform(df["review_text"].tolist()).astype(np.float32).toarray()
    paper2nid = {pid: i for i, pid in enumerate(paper_ids)}
    p = df["Paper_id"].map(paper2nid).to_numpy(dtype=np.int64)
    r = np.arange(len(df), dtype=np.int64)
    g = dgl.heterograph({("paper", "has", "review"): (p, r), ("review", "about", "paper"): (r, p)},
                        num_nodes_dict={"paper": len(paper_ids), "review": len(df)}, idtype=torch.int64)
    g.nodes["paper"].data["feat"] = torch.from_numpy(X_paper)
    g.nodes["review"].data["feat"] = torch.from_numpy(X_review)
    g.nodes["review"].data["label"] = torch.from_numpy(df["label"].to_numpy(dtype=np.int64))
    g.nodes["review"].data["row_id"] = torch.arange(len(df), dtype=torch.int64)
    for name in ("train_mask", "val_mask", "test_mask"):
        g.nodes["review"].data[name] = torch.full((len(df),), name == "test_mask", dtype=torch.bool)
    g.edges[("review", "about", "paper")].data["w"] = torch.ones(len(df), dtype=torch.float32)
    g.edges[("paper", "has", "review")].data["w"] = torch.ones(len(df), dtype=torch.float32)
    graph_dir = work / "external_raw" / "reviewcritique"
    graph_dir.mkdir(parents=True, exist_ok=True)
    graph_path = graph_dir / "graph.bin"
    dgl.save_graphs(str(graph_path), [g])

    feature_npz = work / "E7_external_features.npz"
    payload = {"review_uid": df["review_uid"].astype(str).to_numpy(),
               "row_id": np.arange(len(df), dtype=np.int64),
               "n_claims": ext_features["n_claims"].astype(np.int32),
               "s_mean": ext_features["s_mean"].astype(np.float32)}
    for col in FEATURE_COLS:
        payload[col] = ext_features[col].astype(np.float32)
    np.savez_compressed(str(feature_npz), **payload)

    audit = {
        "created_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "n_papers": int(len(paper_ids)), "n_reviews": int(len(df)),
        "n_edges": int(sum(g.num_edges(e) for e in g.canonical_etypes)),
        "external_tfidf_vocab_size": int(len(graph_vec.vocabulary_)),
        "external_tfidf_shape_paper": list(X_paper.shape), "external_tfidf_shape_review": list(X_review.shape),
        "external_tfidf_nonzero_paper": int(np.count_nonzero(X_paper)),
        "external_tfidf_nonzero_review": int(np.count_nonzero(X_review)),
        "external_tfidf_empty_paper_rows": int(np.sum(np.abs(X_paper).sum(axis=1) == 0)),
        "external_tfidf_empty_review_rows": int(np.sum(np.abs(X_review).sum(axis=1) == 0)),
        "feature_space_fit": feature_space.fit_summary,
        "feature_stats": {k: {"mean": float(df[k].mean()), "std": float(df[k].std()),
                              "min": float(df[k].min()), "max": float(df[k].max())} for k in FEATURE_COLS},
        "feature_std_zero": {k: bool(float(np.asarray(ext_features[k]).std()) == 0.0) for k in FEATURE_COLS},
        "n_claims_total": int(ext_features["n_claims"].sum()),
        "n_claims_min": int(ext_features["n_claims"].min()),
        "n_claims_max": int(ext_features["n_claims"].max()),
        "graph_sha256": sha256_file(str(graph_path)),
        "feature_npz_sha256": sha256_file(str(feature_npz)),
        "graph_path": str(graph_path), "feature_npz_path": str(feature_npz),
        "fit_source": "original TrustReview train rows only, no external labels or external fit",
        "label_used_in_features": False,
    }
    (out / "E7_external_graph_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    feat_table = pd.DataFrame({"review_uid": df["review_uid"], "paper_uid": df["Paper_id"],
                               "n_claims": ext_features["n_claims"], "s_mean": ext_features["s_mean"],
                               **{k: ext_features[k] for k in FEATURE_COLS}})
    feat_table.to_csv(out / "E7_external_features.csv", index=False)
    print("E7_EXTERNAL_GRAPH_BUILT", json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
