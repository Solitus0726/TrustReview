#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import torch as th


HERE = Path(__file__).resolve().parent
E13 = HERE.parent
sys.path.insert(0, str(HERE))
import run_e13


def cfg_out(root, variant, seed):
    return root / "runs" / variant / ("seed_%d" % seed) / "config.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(E13.parents[2] / "Full Experiments" / "code" / "data"))
    ap.add_argument("--e13-root", default=str(E13))
    args = ap.parse_args()
    root = Path(args.e13_root)
    ns = run_e13.make_args(0, args.data_root)
    gp, _, _, _, _, _ = run_e13.load_variant_data(ns, "full")
    xp0 = gp.nodes["paper"].data["x"].detach().cpu().clone()
    xr0 = gp.nodes["review"].data["x"].detach().cpu().clone()
    out = {
        "base_input": {"paper": list(xp0.shape), "review": list(xr0.shape)},
        "A1_no_consistency": {},
        "A3_no_tfidf": {},
    }
    g1, id1, _, _, _, _ = run_e13.load_variant_data(ns, "A1_no_consistency")
    xp1 = g1.nodes["paper"].data["x"].detach().cpu()
    xr1 = g1.nodes["review"].data["x"].detach().cpu()
    out["A1_no_consistency"] = {
        "paper_equal": bool(th.equal(xp1, xp0)),
        "review_first5000_equal": bool(th.equal(xr1, xr0[:, :5000])),
        "review_shape": list(xr1.shape),
        "in_dim_review": int(id1["review"]),
        "passed": bool(th.equal(xp1, xp0) and th.equal(xr1, xr0[:, :5000]) and id1["review"] == 5000),
    }
    g3, id3, _, _, _, _ = run_e13.load_variant_data(ns, "A3_no_tfidf")
    xp3 = g3.nodes["paper"].data["x"].detach().cpu()
    xr3 = g3.nodes["review"].data["x"].detach().cpu()
    c_r = xr0[:, 5000:]
    out["A3_no_tfidf"] = {
        "paper_shape": list(xp3.shape),
        "review_shape": list(xr3.shape),
        "paper_first5000_all_zero": bool((xp3[:, :5000] == 0).all()),
        "review_first5000_all_zero": bool((xr3[:, :5000] == 0).all()),
        "review_last5_equal_original_c_r": bool(th.equal(xr3[:, 5000:], c_r)),
        "c_r_exact_shape": list(c_r.shape),
        "in_dim_unchanged": bool(id3 == {"paper": 5000, "review": 5005}),
        "passed": bool((xp3[:, :5000] == 0).all() and (xr3[:, :5000] == 0).all()
                       and th.equal(xr3[:, 5000:], c_r) and id3 == {"paper": 5000, "review": 5005}),
    }
    shapes = {}
    for variant in ("full", "A1_no_consistency", "A2_no_cross_review", "A3_no_tfidf", "A4_no_gated_residual"):
        ss = []
        for seed in range(5):
            sd = th.load(root / "runs" / variant / ("seed_%d" % seed) / "checkpoint.pt", map_location="cpu")
            ss.append(
                {
                    "n_params": int(sum(v.numel() for v in sd.values())),
                    "paper_input_weight": list(sd["linear_layer.linears.paper.weight"].shape),
                    "review_input_weight": list(sd["linear_layer.linears.review.weight"].shape),
                    "has_alpha": "MECCH_layers.0.alpha.paper" in sd,
                    "has_second_residual": "MECCH_layers.1.residual.paper.weight" in sd,
                }
            )
        shapes[variant] = ss
        assert all(s == ss[0] for s in ss)
    out["parameter_shapes"] = shapes
    out["shape_checks"] = {
        "A1_review_input_5000": all(s["review_input_weight"] == [64, 5000] for s in shapes["A1_no_consistency"]),
        "A1_paper_input_5000": all(s["paper_input_weight"] == [64, 5000] for s in shapes["A1_no_consistency"]),
        "A3_shapes_unchanged_from_full": shapes["A3_no_tfidf"] == shapes["full"],
        "A4_no_alpha_or_residual_keys": all(not s["has_alpha"] and not s["has_second_residual"] for s in shapes["A4_no_gated_residual"]),
        "others_have_alpha_and_residual_keys": all(s["has_alpha"] and s["has_second_residual"] for v in ("full", "A1_no_consistency", "A2_no_cross_review", "A3_no_tfidf") for s in shapes[v]),
    }
    for v in ("A2_no_cross_review", "A4_no_gated_residual"):
        cc = [json.loads(cfg_out(root, v, s).read_text(encoding="utf-8")) for s in range(5)]
        out[v] = {
            "context_encoder_effective": [c.get("context_encoder_effective") for c in cc],
            "residual": [c.get("residual") for c in cc],
        }
    out["config_checks"] = {
        "A2_effective_self_context_all5": all(c == "self" for c in out["A2_no_cross_review"]["context_encoder_effective"]),
        "A2_residual_true_all5": all(c is True for c in out["A2_no_cross_review"]["residual"]),
        "A4_residual_false_all5": all(c is False for c in out["A4_no_gated_residual"]["residual"]),
        "other_variants_residual_true": all(
            json.loads(cfg_out(root, v, s).read_text(encoding="utf-8")).get("residual") is True
            for v in ("full", "A1_no_consistency", "A3_no_tfidf") for s in range(5)
        ),
    }
    out["all_passed"] = bool(
        out["A1_no_consistency"]["passed"] and out["A3_no_tfidf"]["passed"]
        and all(out["shape_checks"].values()) and all(out["config_checks"].values())
    )
    path = root / "results" / "E13_input_validation.json"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if not out["all_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
