#!/usr/bin/env python3
import argparse
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from e7_features import FeatureSpace, text_fields


TZ = timezone(timedelta(hours=8))
EXPECTED = {
    "csv_sha256": "e102f33b2b5dc1108a48819dc8c55e7e40b009a97cfea6a3fb5b289a19f80bd8",
    "feat_all_sha256": "00b688c22e82dbf703f627e4fe94d91bd94201d97a43ac195345d0837efc0b3a",
    "graph_sha256": "3caf56f0c4e8bb5420974bd5f115fa9faa74237b1a66e4f9f0f009a115542bbc",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compare_array(name, got, expected, tol=1e-6):
    got = np.asarray(got)
    expected = np.asarray(expected)
    if got.shape != expected.shape:
        raise ValueError("shape mismatch for {}: {} vs {}".format(name, got.shape, expected.shape))
    g = got.astype(np.float64).ravel()
    e = expected.astype(np.float64).ravel()
    ad = np.abs(g - e)
    out = {
        "name": name,
        "shape": list(got.shape),
        "max_abs_diff": float(ad.max()) if ad.size else 0.0,
        "mean_abs_diff": float(ad.mean()) if ad.size else 0.0,
        "different_float32_count": int(np.count_nonzero(got.astype(np.float32) != expected.astype(np.float32))),
        "allclose_tol": float(tol),
        "passed": bool(ad.size == 0 or ad.max() <= tol),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hashes = {"csv": sha256_file(args.csv), "split": sha256_file(args.split),
              "graph": sha256_file(args.graph), "features": sha256_file(args.features)}
    if hashes["csv"] != EXPECTED["csv_sha256"]:
        raise ValueError("original CSV sha256 mismatch")
    if hashes["graph"] != EXPECTED["graph_sha256"]:
        raise ValueError("original graph sha256 mismatch")
    if hashes["features"] != EXPECTED["feat_all_sha256"]:
        raise ValueError("original feat_all sha256 mismatch")

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df["Paper_id"].astype(str)
    df["label"] = df["label"].astype(int)
    sp = pd.read_csv(args.split)
    if not np.array_equal(sp["row_id"].to_numpy().astype(np.int64), np.arange(len(df))):
        raise ValueError("split row_id not 0..n-1")
    if not np.array_equal(sp["label"].astype(int).to_numpy(), df["label"].to_numpy()):
        raise ValueError("split labels differ from CSV")
    if not (sp["Paper_id"].astype(str).to_numpy() == df["Paper_id"].to_numpy()).all():
        raise ValueError("split Paper_id differs from CSV")
    split_names = {"train": sp["split"].eq("train").to_numpy(),
                   "val": sp["split"].eq("validation").to_numpy(),
                   "test": sp["split"].eq("test").to_numpy()}
    train_idx = np.flatnonzero(split_names["train"])

    gs, _ = dgl.load_graphs(args.graph)
    g = gs[0]
    rid = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    if not np.array_equal(rid, np.arange(len(df))):
        raise ValueError("graph review row_id not 0..n-1")
    masks_ok = {}
    for name, mask_split in split_names.items():
        mask = g.nodes["review"].data[name + "_mask"].numpy().astype(bool)
        masks_ok[name] = bool(np.array_equal(mask, mask_split))
        if not masks_ok[name]:
            raise ValueError("graph {} mask differs from split".format(name))
    if not np.array_equal(g.nodes["review"].data["label"].numpy().astype(np.int64), df["label"].to_numpy()):
        raise ValueError("graph review label differs from CSV")

    print("PREFLIGHT_HASHES_OK", flush=True)
    paper_text, review_text = text_fields(df)
    df["paper_text"] = paper_text
    df["review_text"] = review_text
    space, corpus = FeatureSpace.fit_original(df, train_idx)
    print("PREFLIGHT_FEATURE_VOCAB", json.dumps(space.fit_summary), flush=True)
    paper_text_by_id = df.drop_duplicates("Paper_id").set_index("Paper_id")["paper_text"]
    graph_vec = TfidfVectorizer(max_features=5000, min_df=2, ngram_range=(1, 2), stop_words="english")
    graph_fit_texts = df.loc[train_idx, "paper_text"].tolist() + df.loc[train_idx, "review_text"].tolist()
    graph_vec.fit(graph_fit_texts)
    X_paper = graph_vec.transform(paper_text_by_id.loc[corpus["papers"]]).astype(np.float32).toarray()
    X_review = graph_vec.transform(df["review_text"].tolist()).astype(np.float32).toarray()

    expected = np.load(args.features, allow_pickle=False)
    if not np.array_equal(expected["row_id"].astype(np.int64), rid):
        raise ValueError("feat_all row_id mismatch")
    checks = [
        compare_array("graph_paper_feat_vs_rebuilt_tfidf", X_paper,
                      g.nodes["paper"].data["feat"].numpy(), tol=0.0),
        compare_array("graph_review_feat_vs_rebuilt_tfidf", X_review,
                      g.nodes["review"].data["feat"].numpy(), tol=0.0),
    ]
    print("PREFLIGHT_TFIDF_DONE", json.dumps(checks), flush=True)

    feats = space.compute(df, corpus)
    feature_map = {
        "s_raw": feats["s_mean"].astype(np.float32),
        "z": feats["z"].astype(np.float32),
        "gap_q1": feats["gap_q1"].astype(np.float32),
        "halfsim_q1": feats["halfsim_q1"].astype(np.float32),
        "gap_q3": feats["gap_q3"].astype(np.float32),
        "halfsim_q3": feats["halfsim_q3"].astype(np.float32),
    }
    for name, got in feature_map.items():
        checks.append(compare_array(name + "_vs_feat_all", got, expected[name], tol=1e-5))
    meta = json.loads(str(expected["meta_json"]))
    saved_n_claims = int(meta["n_claims"])
    got_n_claims = int(feats["n_claims"].sum())
    checks.append({"name": "n_claims_total", "expected": saved_n_claims, "rebuilt": got_n_claims,
                   "passed": saved_n_claims == got_n_claims})
    all_passed = all(x.get("passed") for x in checks)
    payload = {
        "created_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "all_passed": bool(all_passed),
        "assets": {"csv": hashes["csv"], "split": hashes["split"], "graph": hashes["graph"],
                   "feat_all": hashes["features"]},
        "n_rows": int(len(df)),
        "n_papers": int(df.Paper_id.nunique()),
        "split_sizes": {k: int(v.sum()) for k, v in split_names.items()},
        "masks_equal_split": masks_ok,
        "fit_summary": space.fit_summary,
        "graph_vec_summary": {
            "vocab_size": int(len(graph_vec.vocabulary_)),
            "max_features": 5000, "min_df": 2, "ngram_range": [1, 2], "stop_words": "english",
            "n_fit_docs": len(graph_fit_texts),
        },
        "n_claims_sum": got_n_claims,
        "checks": checks,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("PREFLIGHT_RESULT", json.dumps({"all_passed": all_passed,
          "checks": checks,
          "elapsed_seconds": payload["elapsed_seconds"]}, ensure_ascii=False), flush=True)
    if not all_passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
