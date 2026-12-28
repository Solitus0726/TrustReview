# T4.2 summary: show the two "matched-subset retrain" columns alongside the main table, and give the paired interval for M4−M0.
# Approach: the 6 runs share the same graph (the split is fixed at graph construction), so the test nodes are identical ->
# Compute ΔAUROC per seed, then cluster bootstrap by paper (resample papers, recompute AUROC on both sides, then subtract).
# Also read in the SMD / drop ratio / fake rate / "length-only" single-feature AUC produced by length_match_full.py.
# Usage (server, working dir ~/trustreview/proj):
#   python t42_analyze.py --csv data/rebu_reviews/dataset0416_rebuttal.csv --dataset all_2type_paper_lmatch \
#       --main_table ~/trustreview/results/t21_main_table.json --match_json ~/trustreview/results/t42_length_match.json \
#       --out ~/trustreview/results/t42_summary.json

import argparse
import glob
import json
import os
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

M4COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"


def auroc(y, p):
    return float(roc_auc_score(y, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--dataset", default="all_2type_paper_lmatch")
    ap.add_argument("--saves", default="saves/MECCH")
    ap.add_argument("--main_table", default=None)
    ap.add_argument("--match_json", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    paper_of_row = df.Paper_id.to_numpy()
    lab_csv = df["label"].astype(int).to_numpy()

    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    row_id = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    id_of_row = {int(r): i for i, r in enumerate(row_id)}

    runs = []
    for d in sorted(glob.glob(os.path.join(args.saves, args.dataset, "*"))):
        ra, rp = os.path.join(d, "run_args.json"), os.path.join(d, "result.txt")
        if not (os.path.exists(ra) and os.path.exists(rp)):
            continue
        with open(ra, encoding="utf-8") as fh:
            a = json.load(fh)
        cols = (a.get("edge_feature_cols") or "").strip()
        feat = str(a.get("edge_feature") or "none")
        if feat in ("none", "") and not cols:
            arm = "M0"
        elif os.path.basename(feat) == "feat_all.npz" and cols == M4COLS:
            arm = "M4"
        else:
            print('  [skipped] %s is not one of the two arms this time (feat=%s cols=%s)' % (os.path.basename(d), feat, cols))
            continue
        runs.append({"dir": d, "run": os.path.basename(d), "arm": arm, "seed": int(a.get("seed", -1))})
    if not runs:
        raise SystemExit('No T4.2 run found under %s' % args.dataset)
    print('Claimed %d runs: %s' % (len(runs), ", ".join("%s/%s(s%d)" % (r["arm"], r["run"], r["seed"]) for r in runs)))

    per_seed, ref_node, ref_paper = {}, None, None
    for r in runs:
        z = np.load(os.path.join(r["dir"], "test_predictions.npz"), allow_pickle=False)
        nid = z["node_id"].astype(np.int64)
        p = z["prob"].astype(np.float64)
        y = z["label"].astype(np.int64)
        if p.ndim == 2:
            p = p[:, 1]
        if ref_node is None:
            ref_node, ref_paper = nid.copy(), paper_of_row[row_id[nid]]
        elif not np.array_equal(nid, ref_node):
            raise SystemExit('test nodes of run %s are inconsistent with other runs — cannot pair' % r["run"])
        per_seed.setdefault(r["seed"], {})[r["arm"]] = {"auroc": auroc(y, p), "y": y, "p": p,
                                                        "row_id": row_id[nid], "run": r["run"]}
    seeds = sorted(s for s in per_seed if {"M0", "M4"} <= set(per_seed[s]))
    if not seeds:
        raise SystemExit('No seed has both M0 and M4')

    n_test = len(ref_node)
    y_ref = per_seed[seeds[0]]["M0"]["y"]
    papers = np.unique(ref_paper)
    grp = {pp: np.where(ref_paper == pp)[0] for pp in papers}

    # Resample intervals by paper: recompute AUROC on both sides within each replicate (cannot resample rows only, since the split is by paper)
    rng = np.random.RandomState(0)
    reps = np.empty(args.n_boot)
    for i in range(args.n_boot):
        pick = rng.randint(0, len(papers), len(papers))
        idx = np.concatenate([grp[papers[j]] for j in pick])
        yy = y_ref[idx]
        if yy.min() == yy.max():
            reps[i] = np.nan
            continue
        ds = [auroc(yy, per_seed[s]["M4"]["p"][idx]) - auroc(yy, per_seed[s]["M0"]["p"][idx]) for s in seeds]
        reps[i] = float(np.mean(ds))
    reps = reps[np.isfinite(reps)]

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "n_test_rows": int(n_test), "n_test_papers": int(len(papers)),
           "n_seeds": len(seeds), "seeds": seeds,
           "note": '6 runs share the same graph and the same split, test nodes checked one by one for consistency; intervals by paper cluster bootstrap',
           "matched_arms": {}}
    for arm in ("M0", "M4"):
        au = [per_seed[s][arm]["auroc"] for s in seeds]
        out["matched_arms"][arm] = {"auroc_per_seed": [round(x, 6) for x in au],
                                    "auroc_mean": round(float(np.mean(au)), 6),
                                    "auroc_sd": round(float(np.std(au, ddof=1)), 6) if len(au) > 1 else None,
                                    "runs": [per_seed[s][arm]["run"] for s in seeds]}
    dlt = [per_seed[s]["M4"]["auroc"] - per_seed[s]["M0"]["auroc"] for s in seeds]
    out["delta_M4_minus_M0"] = {
        "per_seed": [round(x, 6) for x in dlt], "mean": round(float(np.mean(dlt)), 6),
        "ci95_by_paper": [round(float(np.percentile(reps, 2.5)), 6), round(float(np.percentile(reps, 97.5)), 6)],
        "n_boot_used": int(reps.size)}

    if args.match_json and os.path.exists(args.match_json):
        with open(args.match_json, encoding="utf-8") as fh:
            mj = json.load(fh)
        out["matching_report"] = {"protocol": mj.get("protocol"), "n_matched_total": mj.get("n_matched_total"),
                                  "splits": mj.get("splits")}
    if args.main_table and os.path.exists(args.main_table):
        # The main table json structure changes with p2_analysis; here only the top-level keys and the raw records are carried over, and the two columns are compared side by side manually in the report
        with open(args.main_table, encoding="utf-8") as fh:
            mt = json.load(fh)
        out["main_table_reference"] = {
            "path": args.main_table,
            "top_keys": list(mt)[:30] if isinstance(mt, dict) else None,
            "extract": {k: v for k, v in mt.items()
                        if isinstance(v, dict) and k in ("M0", "M4", "arms", "table", "main")} if isinstance(mt, dict) else None}

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print('test rows %d / papers %d; M0 %.4f  M4 %.4f  Δ=%+.4f [%+.4f, %+.4f] (%d seeds)'
          % (n_test, len(papers), out["matched_arms"]["M0"]["auroc_mean"],
             out["matched_arms"]["M4"]["auroc_mean"], out["delta_M4_minus_M0"]["mean"],
             out["delta_M4_minus_M0"]["ci95_by_paper"][0], out["delta_M4_minus_M0"]["ci95_by_paper"][1], len(seeds)))
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
