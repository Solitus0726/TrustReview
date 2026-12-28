#!/usr/bin/env python3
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


E8_ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLS = ["z", "gap_q1", "halfsim_q1", "gap_q3", "halfsim_q3"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace/trustreview/src/trustreview/training/reviewcritique")
    ap.add_argument("--manifest", default="/workspace/trustreview/src/trustreview/training/reviewcritique/data/E8_assignment_manifest.csv")
    ap.add_argument("--e7-manifest", default="/workspace/trustreview/src/trustreview/analysis/zero_shot_reviewcritique/results/E7_external_manifest.csv")
    ap.add_argument("--e7-texts", default="/workspace/trustreview/src/trustreview/analysis/zero_shot_reviewcritique/work/E7_external_texts.jsonl")
    ap.add_argument("--e7-code", default="/workspace/trustreview/src/trustreview/analysis/zero_shot_reviewcritique/code")
    args = ap.parse_args()
    sys.path.insert(0, args.e7_code)
    from e7_features import FeatureSpace, text_fields

    root = Path(args.root)
    out_root = root / "data" / "target_only" / "fixed"
    asg = pd.read_csv(args.manifest)
    asg = asg[(asg["task"] == "fixed") & (asg["fold"] == -1)]
    e7man = pd.read_csv(args.e7_manifest)
    texts = pd.DataFrame([json.loads(l) for l in Path(args.e7_texts).read_text(encoding="utf-8").splitlines() if l.strip()])
    target = e7man[["review_uid", "paper_uid", "expert_label"]].merge(
        texts[["review_uid", "title", "abstract", "review_text"]], on="review_uid", how="left", validate="one_to_one"
    )
    target["review"] = target["review_text"].astype(str)
    target["Paper_id"] = target["paper_uid"].astype(str)
    target["label"] = target["expert_label"].astype(int)
    target["_tpos"] = np.arange(len(target))
    paper_ids = sorted(target["Paper_id"].unique().tolist())
    p_index = {pid: i for i, pid in enumerate(paper_ids)}
    assert len(paper_ids) == 100
    for proto in ("A", "B"):
        take = asg[(asg["protocol"] == proto) & asg["included"]]
        order = take["review_uid"].tolist()
        sub = target.set_index("review_uid").loc[order].reset_index().reset_index(drop=True)
        take = take.set_index("review_uid").loc[order].reset_index()
        # sub has been sorted by review_uid from the order list; use the same boolean ordering.
        use_tr = take["use_for_train"].to_numpy()
        use_va = take["use_for_val"].to_numpy()
        use_te = take["use_for_test"].to_numpy()
        assert int(use_tr.sum()) == 185 and int(use_va.sum()) + int(use_te.sum()) + 185 == len(sub)
        fit_idx = np.flatnonzero(use_tr)
        assert len(fit_idx) == 185
        t0 = time.time()
        fs, _ = FeatureSpace.fit_original(sub, fit_idx)
        fs.fit_summary["fit_scope"] = "E8 target-only fixed merged target training rows only"
        fs.fit_summary["source_train_rows"] = 0
        fs.fit_summary["target_train_rows"] = int(use_tr.sum())
        vec = TfidfVectorizer(max_features=5000, min_df=2, ngram_range=(1, 2), stop_words="english")
        paper_text, review_text = text_fields(sub)
        vec.fit([x for x, m in zip(paper_text, use_tr) if m] + [x for x, m in zip(review_text, use_tr) if m])
        assert len(vec.vocabulary_) == 5000, len(vec.vocabulary_)
        feats = fs.compute(sub)
        xp = vec.transform(target.drop_duplicates("Paper_id").set_index("Paper_id").loc[paper_ids].apply(
            lambda r: str(r["title"]).strip() + " " + str(r["abstract"]).strip(), axis=1).tolist()).astype(np.float32).toarray()
        xr = vec.transform(sub["review"].tolist()).astype(np.float32).toarray()
        xr = np.concatenate([xr, np.stack([feats[c] for c in FEATURE_COLS], axis=1).astype(np.float32)], axis=1)
        assert xr.shape == (len(sub), 5005) and xp.shape == (100, 5000)
        assert np.isfinite(xr).all() and np.isfinite(xp).all()
        p = sub["paper_uid"].map(p_index).to_numpy(dtype=np.int64)
        r = np.arange(len(sub), dtype=np.int64)
        g = dgl.heterograph({("paper", "has", "review"): (p, r), ("review", "about", "paper"): (r, p)},
                            num_nodes_dict={"paper": 100, "review": len(sub)}, idtype=torch.int64)
        g.nodes["paper"].data["feat"] = torch.from_numpy(xp)
        g.nodes["review"].data["feat"] = torch.from_numpy(xr)
        g.nodes["review"].data["label"] = torch.from_numpy(sub["label"].to_numpy(dtype=np.int64))
        g.nodes["review"].data["row_id"] = torch.from_numpy(sub["_tpos"].to_numpy(dtype=np.int64))
        for name, mask in [("train_mask", use_tr), ("val_mask", use_va), ("test_mask", use_te)]:
            g.nodes["review"].data[name] = torch.from_numpy(mask.astype(bool))
        for name, mask in [("source_train_mask", np.zeros(len(sub), dtype=bool)),
                           ("source_val_mask", np.zeros(len(sub), dtype=bool)),
                           ("source_test_mask", np.zeros(len(sub), dtype=bool)),
                           ("target_train_mask", use_tr), ("target_val_mask", use_va), ("target_test_mask", use_te)]:
            g.nodes["review"].data[name] = torch.from_numpy(mask.astype(bool))
        g.edges[("paper", "has", "review")].data["w"] = torch.ones(len(sub), dtype=torch.float32)
        g.edges[("review", "about", "paper")].data["w"] = torch.ones(len(sub), dtype=torch.float32)
        out_dir = out_root / proto
        out_dir.mkdir(parents=True, exist_ok=True)
        dgl.save_graphs(str(out_dir / "graph.bin"), [g])
        meta = {
            "context": "target_only_fixed", "protocol": proto, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "graph_sha256": sha256_file(out_dir / "graph.bin"), "graph_tfidf_vocab_size": int(len(vec.vocabulary_)),
            "graph_tfidf_params": {"max_features": 5000, "min_df": 2, "ngram_range": [1, 2], "stop_words": "english"},
            "fit": fs.fit_summary, "n_target_train": int(use_tr.sum()), "n_target_val": int(use_va.sum()),
            "n_target_test": int(use_te.sum()), "n_target_included": len(sub),
            "n_papers": 100, "n_reviews": len(sub), "split": "paper", "masks": {
                "train": int(use_tr.sum()), "val": int(use_va.sum()), "test": int(use_te.sum())},
            "target_order": order, "target_node_base": 0, "target_paper_order": paper_ids,
            "n_ntypes": list(g.ntypes), "n_etypes": [str(x) for x in g.canonical_etypes],
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("TARGET_ONLY_GRAPH", proto, "n", len(sub), "train", int(use_tr.sum()), "val", int(use_va.sum()),
              "test", int(use_te.sum()), "elapsed", round(time.time()-t0,1), flush=True)


if __name__ == "__main__":
    main()
