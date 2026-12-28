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
REPO_ROOT = Path(__file__).resolve().parents[4]
FEATURE_COLS = ["z", "gap_q1", "halfsim_q1", "gap_q3", "halfsim_q3"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cnt(mask):
    return int(np.asarray(mask).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", required=True, choices=["fixed", "fold0", "fold1", "fold2", "fold3", "fold4"])
    ap.add_argument("--root", default="/workspace/trustreview/src/trustreview/training/reviewcritique")
    ap.add_argument("--orig-csv", default="/workspace/trustreview/src/trustreview/training/main_reference/inputs/dataset0416_rebuttal.csv")
    ap.add_argument("--orig-split", default="/workspace/trustreview/src/trustreview/training/main_reference/inputs/e1_split.csv")
    ap.add_argument("--orig-graph", default="/workspace/trustreview/src/trustreview/analysis/zero_shot_reviewcritique/original_inputs/all_2type_paper/graph.bin")
    ap.add_argument("--e7-code", default="/workspace/trustreview/src/trustreview/analysis/zero_shot_reviewcritique/code")
    ap.add_argument("--manifest", default=str(E8_ROOT / "data" / "E8_assignment_manifest.csv"))
    ap.add_argument("--e7-manifest", default="/workspace/trustreview/src/trustreview/analysis/zero_shot_reviewcritique/results/E7_external_manifest.csv")
    ap.add_argument("--e7-texts", default="/workspace/trustreview/src/trustreview/analysis/zero_shot_reviewcritique/work/E7_external_texts.jsonl")
    ap.add_argument("--audit-dir", default="/workspace/trustreview/src/trustreview/training/reviewcritique/data/audit")
    args = ap.parse_args()
    sys.path.insert(0, args.e7_code)
    from e7_features import FeatureSpace, text_fields

    t0 = time.time()
    root = Path(args.root)
    out_root = root / "data"
    audit_dir = Path(args.audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    task = "fixed" if args.context == "fixed" else "cv"
    fold = -1 if args.context == "fixed" else int(args.context.replace("fold", ""))
    key = args.context

    manifest = pd.read_csv(args.manifest)
    asg = manifest[(manifest["task"] == task) & (manifest["fold"] == fold)].copy()
    assert len(asg) == 2 * 380
    e7man = pd.read_csv(args.e7_manifest)
    text_rows = [json.loads(l) for l in Path(args.e7_texts).read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = pd.DataFrame(text_rows)
    assert len(texts) == 380 and len(e7man) == 380
    target = e7man[["review_uid", "paper_uid", "expert_label"]].merge(
        texts[["review_uid", "title", "abstract", "review_text"]], on="review_uid", how="left", validate="one_to_one"
    )
    assert not target[["title", "abstract", "review_text"]].isna().any().any()
    target["Paper_id"] = target["paper_uid"].astype(str)
    target["review"] = target["review_text"].astype(str)
    target["label"] = target["expert_label"].astype(int)
    target["review_uid"] = target["review_uid"].astype(str)
    assert len(target) == 380 and target["review_uid"].is_unique
    source = pd.read_csv(args.orig_csv)
    split = pd.read_csv(args.orig_split)
    assert len(source) == len(split) == 13747
    assert split["row_id"].to_numpy().tolist() == list(range(13747))
    assert np.array_equal(source["label"].to_numpy(), split["label"].to_numpy())
    assert (split["Paper_id"].astype(str) == source["Paper_id"].astype(str)).all()
    source["Paper_id"] = source["Paper_id"].astype(str)
    source["label"] = source["label"].astype(int)
    source["review"] = source["review"].astype(str)
    assert not source[["title", "review"]].isna().any().any()
    source_missing = {c: int(source[c].isna().sum()) for c in ("title", "abstract", "review")}
    assert source_missing["abstract"] <= 3
    assert set(source["Paper_id"]).isdisjoint(set(target["Paper_id"]))
    src_train_mask = split["split"].eq("train").to_numpy()

    # Load source graph to reuse its exact source edges, node order and labels.
    g0 = dgl.load_graphs(args.orig_graph)[0][0]
    assert list(g0.ntypes) == ["paper", "review"]
    assert g0.num_nodes("paper") == 2896 and g0.num_nodes("review") == 13747
    src_row_id = g0.nodes["review"].data["row_id"].numpy().astype(np.int64)
    assert np.array_equal(src_row_id, np.arange(13747))
    assert np.array_equal(g0.nodes["review"].data["label"].numpy(), source["label"].to_numpy())
    assert np.array_equal(g0.nodes["review"].data["train_mask"].numpy(), src_train_mask)
    r2p = g0.edges(etype=("review", "about", "paper"))[1].numpy().astype(np.int64)
    assert np.array_equal(g0.edges(etype=("review", "about", "paper"))[0].numpy(), np.arange(13747))
    assert np.array_equal(g0.edges(etype=("paper", "has", "review"))[1].numpy(), np.arange(13747))
    p2r_src = g0.edges(etype=("paper", "has", "review"))[0].numpy().astype(np.int64)
    src_paper_ids = np.empty(2896, dtype=object)
    for i in range(13747):
        pid = source["Paper_id"].iat[i]
        if src_paper_ids[r2p[i]] is None:
            src_paper_ids[r2p[i]] = pid
        else:
            assert src_paper_ids[r2p[i]] == pid
    assert all(x is not None for x in src_paper_ids)
    assert len(set(src_paper_ids)) == 2896

    target_paper_ids = sorted(target["Paper_id"].unique().tolist())
    assert len(target_paper_ids) == 100
    tp_index = {pid: i for i, pid in enumerate(target_paper_ids)}
    N_SRC_P, N_SRC_R, N_TGT_P = 2896, 13747, 100
    OFF_P, OFF_R = N_SRC_P, N_SRC_R
    target["_tpos"] = np.arange(len(target))
    src_paper_text = (source["title"].fillna("").astype(str) + " " +
                      source["abstract"].fillna("").astype(str)).tolist()
    source["_paper_text"] = src_paper_text
    src_unique = source.drop_duplicates("Paper_id").set_index("Paper_id")["_paper_text"]
    target["_paper_text"] = target["title"].fillna("").astype(str) + " " + target["abstract"].fillna("").astype(str)
    tgt_unique_text = target.drop_duplicates("Paper_id").set_index("Paper_id")["_paper_text"]
    combined = pd.concat([
        pd.DataFrame({"Paper_id": source["Paper_id"], "title": source["title"], "abstract": source["abstract"],
                      "review": source["review"], "label": source["label"]}),
        pd.DataFrame({"Paper_id": target["Paper_id"], "title": target["title"], "abstract": target["abstract"],
                      "review": target["review"], "label": target["label"]}),
    ], ignore_index=True)
    _, combined_review_text = text_fields(combined)

    # Training membership is same for A and B. Use assertion before fitting.
    tr_sets = {}
    for proto in ("A", "B"):
        sub = asg[(asg["protocol"] == proto) & asg["use_for_train"]]
        tr_sets[proto] = set(sub["review_uid"])
    assert tr_sets["A"] == tr_sets["B"]
    fit_t_uids = tr_sets["A"]
    fit_t_pos = target.index[target["review_uid"].isin(fit_t_uids)].to_numpy()
    n_fit_target = int(len(fit_t_pos))
    # Combined indices of target rows are always 13747 + original target row index.
    fit_idx = np.concatenate([np.flatnonzero(src_train_mask), N_SRC_R + fit_t_pos.astype(np.int64)])
    assert len(fit_idx) == len(np.unique(fit_idx))
    # Scope check: the only target rows in the fit indices are selected training rows.
    assert set(target["review_uid"].iloc[fit_t_pos]) == fit_t_uids
    train_uid_set = set(asg[asg["use_for_train"]]["review_uid"])
    val_uid_set = set(asg[asg["use_for_val"]]["review_uid"])
    test_uid_set = set(asg[asg["use_for_test"]]["review_uid"])
    assert train_uid_set.isdisjoint(val_uid_set) and train_uid_set.isdisjoint(test_uid_set)
    assert val_uid_set.isdisjoint(test_uid_set)
    # Fit both vectorizers on the merged training rows only.
    print("FIT_START", key, "n_fit", len(fit_idx), "source", int(src_train_mask.sum()), "target", n_fit_target, flush=True)
    fs, _ = FeatureSpace.fit_original(combined, fit_idx)
    fs.fit_summary["fit_scope"] = "E8 {} merged training rows only".format(key)
    fs.fit_summary["source_train_rows"] = int(src_train_mask.sum())
    fs.fit_summary["target_train_rows"] = n_fit_target
    fs.fit_summary["target_train_papers"] = int(target.loc[fit_t_pos, "Paper_id"].nunique())
    graph_vec = TfidfVectorizer(max_features=5000, min_df=2, ngram_range=(1, 2), stop_words="english")
    train_mask_for_vec = np.zeros(len(combined), dtype=bool)
    train_mask_for_vec[fit_idx] = True
    fit_paper_text, fit_review_text = text_fields(combined)
    graph_vec.fit([x for x, m in zip(fit_paper_text, train_mask_for_vec) if m] +
                  [x for x, m in zip(fit_review_text, train_mask_for_vec) if m])
    assert len(graph_vec.vocabulary_) == 5000, len(graph_vec.vocabulary_)
    print("FIT_DONE", key, fs.fit_summary, "vocab", len(graph_vec.vocabulary_), "elapsed", round(time.time()-t0,1), flush=True)

    # Source-domain features use all source rows for transform and per-paper z in source only.
    source["_paper_text"] = src_paper_text
    source_feats = fs.compute(source)
    Xp_src = graph_vec.transform(src_unique.loc[src_paper_ids].tolist()).astype(np.float32).toarray()
    Xr_src = graph_vec.transform(source["review"].tolist()).astype(np.float32).toarray()
    # source review order is original CSV order = row_id.
    Xr_src = Xr_src[src_row_id]
    Xrev_src = np.concatenate([Xr_src, np.stack([source_feats[c] for c in FEATURE_COLS], axis=1).astype(np.float32)], axis=1)
    assert Xp_src.shape == (2896, 5000) and Xrev_src.shape == (13747, 5005)

    for proto in ("A", "B"):
        sub = asg[(asg["protocol"] == proto) & asg["included"]].sort_values("review_uid").copy()
        # Target review node order is sorted review_uid within included set.
        order_uid = sub["review_uid"].tolist()
        target_sub = target.set_index("review_uid").loc[order_uid].reset_index()
        target_sub["_paper_text"] = target_sub["title"].fillna("").astype(str) + " " + target_sub["abstract"].fillna("").astype(str)
        tfeat = fs.compute(target_sub)
        Xr_tgt = graph_vec.transform(target_sub["review"].tolist()).astype(np.float32).toarray()
        Xrev_tgt = np.concatenate([Xr_tgt, np.stack([tfeat[c] for c in FEATURE_COLS], axis=1).astype(np.float32)], axis=1)
        Xp_tgt = graph_vec.transform(tgt_unique_text.loc[target_paper_ids].tolist()).astype(np.float32).toarray()
        assert Xrev_tgt.shape[1] == 5005 and Xp_tgt.shape == (100, 5000)
        assert np.isfinite(Xrev_tgt).all() and np.isfinite(Xp_tgt).all()
        n_t = len(order_uid)
        # Build combined graph over all source + all 100 target papers + selected target reviews.
        p2r_src = g0.edges(etype=("paper", "has", "review"))[0].numpy().astype(np.int64)
        p_t = np.array([OFF_P + tp_index[p] for p in target_sub["paper_uid"]], dtype=np.int64)
        r_t = np.arange(OFF_R, OFF_R + n_t, dtype=np.int64)
        data = {
            ("paper", "has", "review"): (np.concatenate([p2r_src, p_t]), np.concatenate([np.arange(13747), r_t])),
            ("review", "about", "paper"): (np.concatenate([np.arange(13747), r_t]), np.concatenate([r2p, p_t])),
        }
        g = dgl.heterograph(data, num_nodes_dict={"paper": N_SRC_P + N_TGT_P, "review": N_SRC_R + n_t}, idtype=torch.int64)
        g.nodes["paper"].data["feat"] = torch.from_numpy(np.concatenate([Xp_src, Xp_tgt], axis=0)).float()
        g.nodes["review"].data["feat"] = torch.from_numpy(np.concatenate([Xrev_src, Xrev_tgt], axis=0)).float()
        labels = np.concatenate([source["label"].to_numpy(dtype=np.int64), target_sub["label"].to_numpy(dtype=np.int64)])
        g.nodes["review"].data["label"] = torch.from_numpy(labels).long()
        row_id = np.concatenate([src_row_id, (N_SRC_R + target_sub["_tpos"].to_numpy())]).astype(np.int64)
        g.nodes["review"].data["row_id"] = torch.from_numpy(row_id)
        use_tr = target_sub["review_uid"].isin(train_uid_set).to_numpy()
        use_va = target_sub["review_uid"].isin(val_uid_set).to_numpy()
        use_te = target_sub["review_uid"].isin(test_uid_set).to_numpy()
        # source train only: source val/test masks are not used for selection in E8.
        train_mask = np.concatenate([src_train_mask, use_tr])
        val_mask = np.concatenate([np.zeros(13747, dtype=bool), use_va])
        test_mask = np.concatenate([np.zeros(13747, dtype=bool), use_te])
        assert int(use_tr.sum()) == n_fit_target
        assert cnt(train_mask) == 9629 + n_fit_target
        for name, m in [("train_mask", train_mask), ("val_mask", val_mask), ("test_mask", test_mask),
                        ("source_train_mask", np.concatenate([src_train_mask, np.zeros(n_t, dtype=bool)])),
                        ("source_val_mask", np.concatenate([g0.nodes["review"].data["val_mask"].numpy().astype(bool), np.zeros(n_t, dtype=bool)])),
                        ("source_test_mask", np.concatenate([g0.nodes["review"].data["test_mask"].numpy().astype(bool), np.zeros(n_t, dtype=bool)])),
                        ("target_train_mask", np.concatenate([np.zeros(13747, dtype=bool), use_tr])),
                        ("target_val_mask", np.concatenate([np.zeros(13747, dtype=bool), use_va])),
                        ("target_test_mask", np.concatenate([np.zeros(13747, dtype=bool), use_te]))]:
            g.nodes["review"].data[name] = torch.from_numpy(m.astype(bool))
        assert use_tr.sum() + use_va.sum() + use_te.sum() == n_t
        assert cnt(val_mask) > 0 and cnt(test_mask) > 0 and cnt(train_mask) == 9629 + int(use_tr.sum())
        for m in (train_mask, val_mask, test_mask):
            assert int(m.sum()) > 0
        g.edges[("paper", "has", "review")].data["w"] = torch.ones(g.num_edges(("paper", "has", "review")), dtype=torch.float32)
        g.edges[("review", "about", "paper")].data["w"] = torch.ones(g.num_edges(("review", "about", "paper")), dtype=torch.float32)
        out_dir = out_root / "graphs" / key / proto
        out_dir.mkdir(parents=True, exist_ok=True)
        dgl.save_graphs(str(out_dir / "graph.bin"), [g])
        meta = {
            "context": key, "protocol": proto, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "source_graph": args.orig_graph, "source_graph_sha256": sha256_file(args.orig_graph),
            "fit_indices_kind": "source_train_plus_target_selected_train",
            "fit": fs.fit_summary, "graph_tfidf_vocab_size": int(len(graph_vec.vocabulary_)),
            "source_missing_text_values": source_missing,
            "graph_tfidf_params": {"max_features": 5000, "min_df": 2, "ngram_range": [1, 2], "stop_words": "english"},
            "n_source_train": int(src_train_mask.sum()), "n_target_train": int(use_tr.sum()),
            "n_target_val": int(use_va.sum()), "n_target_test": int(use_te.sum()),
            "n_target_included": n_t, "n_papers": int(g.num_nodes("paper")), "n_reviews": int(g.num_nodes("review")),
            "n_ntypes": list(g.ntypes), "n_etypes": [str(x) for x in g.canonical_etypes],
            "split": "paper", "graph_sha256": sha256_file(out_dir / "graph.bin"),
            "masks": {"train": cnt(train_mask), "val": cnt(val_mask), "test": cnt(test_mask)},
            "target_order": order_uid,
            "target_node_base": N_SRC_R, "target_paper_order": target_paper_ids,
            "source_paper_order": src_paper_ids.tolist(),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("GRAPH_SAVED", key, proto, n_t, "train", cnt(train_mask), "val", cnt(val_mask), "test", cnt(test_mask), "time", round(time.time()-t0,1), flush=True)
    print("CONTEXT_DONE", key, "elapsed", round(time.time()-t0,1), flush=True)


if __name__ == "__main__":
    main()
