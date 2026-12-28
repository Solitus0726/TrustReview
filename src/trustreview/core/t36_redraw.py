# T3.6 redraw material: paper Table 3 (relation ablation, group D) and Figure 5 (hyperparameter curves + encoder/split-ratio blocks).
# Read only the run summary table, no training. Usage (works locally):
#   python t36_redraw.py --index "../results/p3_run_index_full.tsv" --out "../results/t36_redraw.json"

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np

KNOBS = ["lr", "hidden", "n_layers", "dropout", "weight_decay", "batch_size", "max_mp_length"]
BASE = {"lr": 0.005, "hidden": 4, "n_layers": 2, "dropout": 0.5,
        "weight_decay": 0.001, "batch_size": 128, "max_mp_length": 4}


def stat(vals):
    a = np.array([float(v) for v in vals if v not in (None, "", "None")], dtype=float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": round(float(a.mean()), 6),
            "sd": round(float(a.std(ddof=1)), 6) if a.size > 1 else None,
            "min": round(float(a.min()), 6), "max": round(float(a.max()), 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=os.path.join("..", "results", "p3_run_index_full.tsv"))
    ap.add_argument("--out", default=os.path.join("..", "results", "t36_redraw.json"))
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(args.index, encoding="utf-8"), delimiter="\t")
            if (r.get("status") or "") == "done"]
    print('Loaded %d completed runs' % len(rows))
    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "n_runs": len(rows)}

    # --- Material for redrawing paper Table 3: Group D relation ablation (three graph types, 3 seeds each) + three graph-type baselines ---
    d_arms = ["M0|3t", "M0|3t|no_ewrite", "M0|3t|no_eabout", "M0|3t|no_ereview"]
    t3 = {}
    for arm in d_arms:
        sel = [r for r in rows if r["dataset"] == "all_3type_paper" and r["arm"] == arm]
        if not sel:
            continue
        t3[arm] = {"n": len(sel),
                   "seeds": sorted(int(r["seed"]) for r in sel),
                   "acc": stat([r["acc"] for r in sel]),
                   "auroc": stat([r["auroc"] for r in sel]),
                   "macro_f1": stat([r["macro_f1"] for r in sel]),
                   "epochs": stat([r["epochs"] for r in sel]),
                   "per_seed": {r["seed"]: {"acc": r["acc"], "auroc": r["auroc"]} for r in sel}}
    # Difference from baseline (paired per seed, common seeds only)
    if "M0|3t" in t3:
        base = {r["seed"]: r for r in rows if r["dataset"] == "all_3type_paper" and r["arm"] == "M0|3t"}
        for arm in d_arms[1:]:
            sel = [r for r in rows if r["dataset"] == "all_3type_paper" and r["arm"] == arm]
            d = [float(r["auroc"]) - float(base[r["seed"]]["auroc"]) for r in sel if r["seed"] in base]
            if d:
                t3.setdefault(arm, {})["delta_vs_base"] = stat(d)
    out["table3_relation_ablation"] = {
        "note": 'Redraw material for the relation ablation in Paper Table 3; 3 seeds on each of the three-type figures; differences are paired by the same seed',
        "arms": t3}

    # --- Material for redrawing paper Figure 5: single-variable hyperparameter curves on the main configuration ---
    def is_base(a):
        # M4 main definition + all knobs at baseline level
        if a.get("arm") != "M4" or a.get("dataset") != "all_2type_paper":
            return False
        try:
            return (abs(float(a["lr"]) - 0.005) < 1e-9 and abs(float(a["hidden"]) - 64) < 1e-9
                    and abs(float(a["mp"]) - 4) < 1e-9)
        except (TypeError, ValueError, KeyError):
            return False

    fig5 = defaultdict(lambda: defaultdict(list))
    base_vals = []
    for r in rows:
        if r["dataset"] != "all_2type_paper" or r["arm"] != "M4":
            continue
        if is_base(r):
            base_vals.append(r["auroc"])
        # Look only at single-variable deviations: when not all knobs are available from provenance run_args, use the lr/hidden/mp columns in the index
        for knob, col in (("lr", "lr"), ("hidden_dim", "hidden"), ("max_mp_length", "mp")):
            v = r.get(col)
            if v in (None, "", "None"):
                continue
            b = {"lr": "0.005", "hidden_dim": "64", "max_mp_length": "4"}[knob]
            if abs(float(v) - float(b)) > 1e-9:
                fig5[knob][str(v)].append(r["auroc"])
    out["figure5_hyperparams"] = {
        "note": 'Redraw material for Figure 5 of the paper; single-variable deviation from the main-case configuration; index carries only the lr/hidden/mp three columns,'
                'The other four knobs (n_layers/dropout/weight_decay/batch_size) must be read per run from run_args.json',
        "baseline": stat(base_vals),
        "curves": {k: {lv: stat(vv) for lv, vv in sorted(v.items())} for k, v in fig5.items()}}

    # --- Encoder and training-set ratio block (part of the hyperparameter settings table, must not be placed alongside the main table) ---
    blocks = {}
    for ds in ["enc_minilm", "enc_bgebase", "enc_bgelarge",
               "all_2type_paper_r6020", "all_2type_paper_r8010"]:
        sel = [r for r in rows if r["dataset"] == ds]
        if sel:
            blocks[ds] = {"n": len(sel), "auroc": stat([r["auroc"] for r in sel]),
                          "acc": stat([r["acc"] for r in sel]),
                          "seeds": sorted(int(r["seed"]) for r in sel)}
    # Main-rule three-seed reference (all_2type_paper dirs 15/16/17; must restrict to the dataset,
    # Otherwise /15 /16 /17 from the three graph types or other datasets would be mixed in; this happened on the first run and dragged the mean down to 0.8818)
    ref = [r for r in rows if r["dataset"] == "all_2type_paper"
           and os.path.basename(r["dir"]) in ("15", "16", "17")]
    if ref:
        blocks['all_2type_paper (main setting, same 3 seeds)'] = {
            "n": len(ref), "auroc": stat([r["auroc"] for r in ref]),
            "acc": stat([r["acc"] for r in ref]), "dirs": [r["dir"] for r in ref]}
    out["setting_table_blocks"] = {"note": 'Encoder and training-set ratio block; blocks with changed splits are not listed alongside the main table', "blocks": blocks}

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print('Write out %s' % args.out)
    print('Table 3 arm count %d; Figure 5 knobs %s; settings table block %d' %
          (len(t3), list(fig5.keys()), len(blocks)))


if __name__ == "__main__":
    main()
