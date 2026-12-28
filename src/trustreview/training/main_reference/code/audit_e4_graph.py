#!/usr/bin/env python
"""Independent structural and numerical audit of a built E4 graph."""

import argparse
import hashlib
import json
from pathlib import Path

import dgl
import numpy as np
import torch


COLS = ["z", "gap_q1", "halfsim_q1", "gap_q3", "halfsim_q3"]


def tensor_sha256(arr):
    a = np.ascontiguousarray(arr.detach().cpu().numpy())
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(tuple(a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-graph", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--feat-npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=["full", "nested"], required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    base = dgl.load_graphs(a.base_graph)[0][0]
    g = dgl.load_graphs(a.graph)[0][0]
    npz = np.load(a.feat_npz, allow_pickle=True)
    checks = []

    def ck(name, cond, detail=None):
        checks.append({"name": name, "passed": bool(cond), "detail": detail})
        if not cond:
            raise AssertionError(name + " " + repr(detail))

    ck("ntypes", set(g.ntypes) == {"paper", "review", "reviewer"}, list(g.ntypes))
    ck("counts", int(g.num_nodes("paper")) == 2896 and int(g.num_nodes("review")) == 13747 and int(g.num_nodes("reviewer")) == 13747,
       {n: int(g.num_nodes(n)) for n in g.ntypes})
    expected = {("paper", "has", "review"), ("review", "about", "paper"),
                ("review", "written_by", "reviewer"), ("reviewer", "writes", "review")}
    if a.variant == "full":
        expected |= {("paper", "reviewed_by", "reviewer"), ("reviewer", "reviews", "paper")}
    ck("canonical_etypes", set(g.canonical_etypes) == expected, [list(x) for x in g.canonical_etypes])
    ck("all_13747_edges", all(int(g.num_edges(e)) == 13747 for e in g.canonical_etypes),
       {str(e): int(g.num_edges(e)) for e in g.canonical_etypes})
    for e in (("paper", "has", "review"), ("review", "about", "paper")):
        x, y = base.edges(etype=e)
        u, v = g.edges(etype=e)
        ck("base_edges_" + str(e), np.array_equal(x.cpu().numpy(), u.cpu().numpy()) and np.array_equal(y.cpu().numpy(), v.cpu().numpy()))
    r = np.arange(13747, dtype=np.int64)
    ck("has_dst_order", np.array_equal(g.edges(etype=("paper", "has", "review"))[1].cpu().numpy(), r))
    ck("about_src_order", np.array_equal(g.edges(etype=("review", "about", "paper"))[0].cpu().numpy(), r))
    ck("written_by_review_order", np.array_equal(g.edges(etype=("review", "written_by", "reviewer"))[0].cpu().numpy(), r))
    ck("written_by_reviewer_one_to_one", np.array_equal(g.edges(etype=("review", "written_by", "reviewer"))[1].cpu().numpy(), r))
    ck("writes_reviewer_one_to_one", np.array_equal(g.edges(etype=("reviewer", "writes", "review"))[0].cpu().numpy(), r))
    ck("writes_review_order", np.array_equal(g.edges(etype=("reviewer", "writes", "review"))[1].cpu().numpy(), r))
    if a.variant == "full":
        paper = g.edges(etype=("reviewer", "reviews", "paper"))[1].cpu().numpy()
        ck("reviews_paper_matches_about", np.array_equal(paper, g.edges(etype=("review", "about", "paper"))[1].cpu().numpy()))
        ck("reviewer_paper_reverse", np.array_equal(g.edges(etype=("paper", "reviewed_by", "reviewer"))[1].cpu().numpy(), np.arange(13747)))
    for key in ("label", "row_id", "train_mask", "val_mask", "test_mask"):
        ck("copy_" + key, torch.equal(g.nodes["review"].data[key].cpu(), base.nodes["review"].data[key].cpu()))
    ck("masks_sizes", [int(g.nodes["review"].data[k].sum()) for k in ("train_mask", "val_mask", "test_mask")] == [9629, 2051, 2067])
    base_p = base.nodes["paper"].data["feat"].detach().cpu().float()
    base_r = base.nodes["review"].data["feat"].detach().cpu().float()
    p = g.nodes["paper"].data["feat"].detach().cpu().float()
    rv = g.nodes["review"].data["feat"].detach().cpu().float()
    au = g.nodes["reviewer"].data["feat"].detach().cpu().float()
    extra = torch.from_numpy(np.stack([npz[k].astype(np.float32) for k in COLS], axis=1))
    ck("paper_feat_equal_base", torch.equal(p, base_p), list(p.shape))
    ck("review_feat_shape", tuple(rv.shape) == (13747, 5005), list(rv.shape))
    ck("review_feat_first5000_equal_base", torch.equal(rv[:, :5000], base_r))
    ck("review_feat_extra_equal_npz", torch.equal(rv[:, 5000:], extra))
    ck("reviewer_feat_equal_reviewer_input", torch.equal(au, rv), list(au.shape))
    ck("reviewer_mean_exact", torch.equal(au, torch.zeros_like(au).index_add_(0, torch.arange(13747), rv)))
    ck("finite", bool(torch.isfinite(p).all() and torch.isfinite(rv).all() and torch.isfinite(au).all()))
    ck("reviewer_nonempty", bool((au.abs().sum(1) > 0).all()))
    report = {"checks": checks, "n_checks": len(checks), "all_passed": all(c["passed"] for c in checks),
              "variant": a.variant,
              "num_nodes": {n: int(g.num_nodes(n)) for n in g.ntypes},
              "num_edges": {str(e): int(g.num_edges(e)) for e in g.canonical_etypes},
              "feature_sha256": {"paper": tensor_sha256(p), "review": tensor_sha256(rv), "reviewer": tensor_sha256(au)},
              "input_feature_npz": a.feat_npz,
              "graph_file": a.graph,
              "base_graph": a.base_graph}
    with out.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("GRAPH_AUDIT_PASSED", a.variant, len(checks), report["feature_sha256"])


if __name__ == "__main__":
    main()
