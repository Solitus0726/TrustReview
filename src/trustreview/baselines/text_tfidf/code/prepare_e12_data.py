#!/usr/bin/env python3
# Build and audit the E12 self-built and ReviewCritique E8-B index data.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from e12_common import write_json, sha256_file


def counts_for(indices, labels, papers):
    y = labels[indices]
    return {
        "n": int(len(indices)),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
        "n_papers": int(len(set(papers[indices].tolist()))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-csv", required=True)
    ap.add_argument("--source-split", required=True)
    ap.add_argument("--target-texts", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    expected_hashes = {
        "dataset0416_rebuttal.csv": "aaab888ce805da3aa0f590dc46c6579fbc9727c4d89871bedc17eb7cb971f46f",
        "e1_split.csv": "bb624008e1b6a8d1bf6d5770f2ac0010667d02f7263c2d874ce3e82338f826a9",
        "E8_assignment_manifest.csv": "39387af03bc6cace9ff669525e84e50f2bc8c0a92b5c56cf9525a7f2e4307ac4",
    }
    for path, expected in [
        (args.source_csv, expected_hashes["dataset0416_rebuttal.csv"]),
        (args.source_split, expected_hashes["e1_split.csv"]),
        (args.manifest, expected_hashes["E8_assignment_manifest.csv"]),
    ]:
        got = sha256_file(path)
        if got != expected:
            raise ValueError("input hash mismatch: " + path + " " + got)

    src = pd.read_csv(args.source_csv)
    split = pd.read_csv(args.source_split)
    manifest = pd.read_csv(args.manifest)
    with open(args.target_texts, "r", encoding="utf-8") as f:
        target_raw = [json.loads(line) for line in f if line.strip()]

    expected_cols = ["Paper_id", "title", "abstract", "reviewer", "review", "label", "source", "file_source"]
    if list(src.columns) != expected_cols:
        raise ValueError("unexpected source columns")
    if len(src) != 13747 or len(split) != 13747:
        raise ValueError("source row count changed")
    if list(split.columns) != ["row_id", "Paper_id", "label", "split"]:
        raise ValueError("unexpected split columns")
    if not np.array_equal(split.row_id.to_numpy(), np.arange(len(src))):
        raise ValueError("split row_id is not 0..N-1")
    if not np.array_equal(src.Paper_id.astype(str).to_numpy(), split.Paper_id.astype(str).to_numpy()):
        raise ValueError("split Paper_id mismatch")
    if not np.array_equal(src.label.to_numpy(), split.label.to_numpy()):
        raise ValueError("split label mismatch")

    split_counts = split.split.value_counts().to_dict()
    if split_counts != {"train": 9629, "validation": 2051, "test": 2067}:
        raise ValueError("split counts changed: " + str(split_counts))
    if split[split.split == "train"].label.value_counts().to_dict() != {0: 5006, 1: 4623}:
        raise ValueError("train label counts changed")

    if len(target_raw) != 380 or len({x["review_uid"] for x in target_raw}) != 380:
        raise ValueError("target text table is not 380 unique reviews")
    needed = {"review_uid", "paper_uid", "title", "abstract", "review_text"}
    for row in target_raw:
        if not needed.issubset(row):
            raise ValueError("target fields missing")

    fixed_b = manifest[(manifest["task"] == "fixed") & (manifest["protocol"] == "B")].copy()
    if len(fixed_b) != 380 or fixed_b.review_uid.nunique() != 380:
        raise ValueError("fixed B manifest shape changed")
    if fixed_b.groupby("review_uid").expert_label.nunique().max() != 1:
        raise ValueError("target label varies by uid")
    if set(fixed_b.review_uid.astype(str)) != {x["review_uid"] for x in target_raw}:
        raise ValueError("target text and fixed B uid sets differ")
    if fixed_b.natural_split.value_counts().to_dict() != {"train": 266, "val": 56, "test": 58}:
        raise ValueError("natural target split counts changed")

    target_raw = sorted(target_raw, key=lambda x: str(x["review_uid"]))
    target_label = fixed_b.drop_duplicates("review_uid").set_index("review_uid")["expert_label"].to_dict()
    target_natural = fixed_b.drop_duplicates("review_uid").set_index("review_uid")["natural_split"].to_dict()

    examples = []
    src_paper = src.Paper_id.astype(str).to_numpy()
    src_label = src.label.to_numpy(dtype=np.int64)
    for i in range(len(src)):
        row_id = int(split.row_id.iloc[i])
        examples.append({
            "example_index": len(examples),
            "example_id": f"S{row_id}",
            "review_uid": f"S{row_id}",
            "paper_uid": src_paper[i],
            "label": int(src_label[i]),
            "source_row_id": row_id,
            "origin": "source",
            "natural_split": str(split.split.iloc[i]),
        })
    source_train_n = len(examples)
    for t in target_raw:
        uid = str(t["review_uid"])
        examples.append({
            "example_index": len(examples),
            "example_id": uid,
            "review_uid": uid,
            "paper_uid": str(t["paper_uid"]),
            "label": int(target_label[uid]),
            "source_row_id": -1,
            "origin": "reviewcritique",
            "natural_split": str(target_natural[uid]),
        })
    examples = pd.DataFrame(examples)
    if len(examples) != 14127:
        raise ValueError("combined example count changed")
    if examples.origin.value_counts().to_dict() != {"source": 13747, "reviewcritique": 380}:
        raise ValueError("origin count changed")
    if examples['label'].value_counts().to_dict() != {0: 7263, 1: 6864}:
        raise ValueError("combined label totals changed")
    if examples[examples.origin == "reviewcritique"]['label'].value_counts().to_dict() != {0: 108, 1: 272}:
        raise ValueError("target label totals changed")

    target_index = {uid: int(i) for uid, i in examples.loc[examples.origin == "reviewcritique", ["review_uid", "example_index"]].itertuples(index=False, name=None)}
    src_indices = examples.loc[examples.origin == "source", ["natural_split", "example_index"]]
    orig_train = src_indices.loc[src_indices.natural_split == "train", "example_index"].to_numpy(dtype=np.int64)
    orig_val = src_indices.loc[src_indices.natural_split == "validation", "example_index"].to_numpy(dtype=np.int64)
    orig_test = src_indices.loc[src_indices.natural_split == "test", "example_index"].to_numpy(dtype=np.int64)
    if (len(orig_train), len(orig_val), len(orig_test)) != (9629, 2051, 2067):
        raise ValueError("original context counts changed")

    target_train = np.array([target_index[str(x)] for x in fixed_b.loc[fixed_b.use_for_train.astype(bool), "review_uid"]], dtype=np.int64)
    target_val = np.array([target_index[str(x)] for x in fixed_b.loc[fixed_b.use_for_val.astype(bool), "review_uid"]], dtype=np.int64)
    target_test = np.array([target_index[str(x)] for x in fixed_b.loc[fixed_b.use_for_test.astype(bool), "review_uid"]], dtype=np.int64)
    if (len(target_train), len(target_val), len(target_test)) != (185, 56, 58):
        raise ValueError("E8-B review context counts changed")
    rc_train = np.concatenate([orig_train, target_train])
    if len(rc_train) != 9814 or len(set(rc_train.tolist())) != 9814:
        raise ValueError("combined training count changed")

    for name, arr in [("orig_train", orig_train), ("orig_val", orig_val), ("orig_test", orig_test),
                      ("rc_train", rc_train), ("rc_val", target_val), ("rc_test", target_test)]:
        if len(arr) != len(set(arr.tolist())):
            raise ValueError(name + " has duplicate indices")
    for a, b in [(set(orig_train), set(orig_val)), (set(orig_train), set(orig_test)), (set(orig_val), set(orig_test)),
                 (set(rc_train), set(target_val)), (set(rc_train), set(target_test)), (set(target_val), set(target_test))]:
        if a & b:
            raise ValueError("context split overlap")

    labels = examples.label.to_numpy(dtype=np.int64)
    papers = examples.paper_uid.astype(str).to_numpy()
    contexts = {
        "original": {"train": orig_train.tolist(), "validation": orig_val.tolist(), "test": orig_test.tolist(),
                     "counts": {
                         "train": counts_for(orig_train, labels, papers),
                         "validation": counts_for(orig_val, labels, papers),
                         "test": counts_for(orig_test, labels, papers),
                     }},
        "reviewcritique_e8b": {"train": rc_train.tolist(), "validation": target_val.tolist(), "test": target_test.tolist(),
                               "counts": {
                                   "train": counts_for(rc_train, labels, papers),
                                   "validation": counts_for(target_val, labels, papers),
                                   "test": counts_for(target_test, labels, papers),
                               },
                               "target_counts": {
                                   "train": counts_for(target_train, labels, papers),
                                   "validation": counts_for(target_val, labels, papers),
                                   "test": counts_for(target_test, labels, papers),
                               }},
    }
    if contexts["reviewcritique_e8b"]["counts"]["train"]["n"] != 9814:
        raise ValueError("rc total mismatch")
    if contexts["reviewcritique_e8b"]["counts"]["validation"] != {"n": 56, "n_pos": 39, "n_neg": 17, "n_papers": 15}:
        raise ValueError("rc validation counts changed")
    if contexts["reviewcritique_e8b"]["counts"]["test"] != {"n": 58, "n_pos": 41, "n_neg": 17, "n_papers": 15}:
        raise ValueError("rc test counts changed")
    if contexts["reviewcritique_e8b"]["target_counts"]["train"] != {"n": 185, "n_pos": 111, "n_neg": 74, "n_papers": 70}:
        raise ValueError("rc target train counts changed")

    for uid in ["RC001_review1"]:
        if uid not in target_index:
            raise ValueError("expected target uid missing")

    missing = {c: int(src[c].isna().sum()) for c in ["title", "abstract", "review", "label"]}
    if missing["title"] or missing["review"] or missing["label"] or missing["abstract"] != 3:
        raise ValueError("unexpected source text/label missing pattern: " + str(missing))
    target_missing = {c: int(sum(not str(x.get(c, "")).strip() for x in target_raw)) for c in ["title", "abstract", "review_text"]}
    if any(target_missing.values()):
        raise ValueError("target text missing: " + str(target_missing))

    pd.DataFrame(examples).to_csv(out_dir / "E12_examples.csv", index=False)
    write_json(out_dir / "E12_contexts.json", contexts)

    audit = {
        "inputs": {
            "source_csv": {"path": str(args.source_csv), "sha256": sha256_file(args.source_csv)},
            "source_split": {"path": str(args.source_split), "sha256": sha256_file(args.source_split)},
            "target_texts": {"path": str(args.target_texts), "sha256": sha256_file(args.target_texts)},
            "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        },
        "source": {
            "n_rows": int(len(src)), "split_counts": split_counts,
            "label_counts_train": split[split.split == "train"].label.value_counts().to_dict(),
            "label_counts_total": src.label.value_counts().to_dict(),
            "missing_text_fields": missing,
            "papers": int(src.Paper_id.nunique()),
        },
        "reviewcritique": {
            "n_rows": 380, "n_papers": int(fixed_b.paper_uid.nunique()),
            "label_counts": fixed_b.drop_duplicates("review_uid").expert_label.value_counts().to_dict(),
            "natural_split_counts": fixed_b.natural_split.value_counts().to_dict(),
            "missing_text_fields": target_missing,
            "e8b_strict_counts": {"train": 185, "validation": 56, "test": 58},
        },
        "contexts": {k: {kk: v["counts"][kk] for kk in ["train", "validation", "test"]} for k, v in contexts.items()},
        "checks": {
            "source_hashes_match_e1_e8": True,
            "split_ids_labels_aligned": True,
            "target_uid_matches_manifest": True,
            "no_train_val_test_overlap": True,
            "reviewcritique_train_is_9629_plus_185": True,
            "reviewcritique_target_counts_match_e8b": True,
        },
    }
    write_json(out_dir / "E12_dataset_audit.json", audit)
    print("E12_CONTEXTS_OK", json.dumps({k: v["counts"] for k, v in contexts.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
