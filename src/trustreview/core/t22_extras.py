# T2.2's two supplementary computations (neither uses GPU):
# 1 796 LLM-simulated real reviews (LLM-R) on a separate row: detection status and false-positive rate for all 796 in the library,
# Used to answer "does the model rely on a style shortcut to classify LLM-written reviews as fake" (plan §5.5). Uses all-node probabilities from dump_run_probs.
# 2 Recompute the table from the early reply materials where "real-opinion AUC and fake-opinion AUC were both written as 85.28":
# Report AUC under four labeling conventions (positive=fake / positive=true) and one-vs-rest, and note that 85.28 cannot be reproduced from our runs.
# Usage (server, working dir ~/trustreview/proj):
#   python t22_extras.py --index ~/trustreview/results/p2_run_index.tsv --dataset all_2type_paper \
#       --probs_dir ~/trustreview/results/p2_probs --out ~/trustreview/results/t22_extras.json

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ARMS = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]
PAIRS = [("ORIG", "CONCAT"), ("ORIG", 'LLM fake'), ('LLM real', 'LLM fake'), ("CONCAT", 'LLM fake')]
POSITIVE = {("ORIG", "CONCAT"): "CONCAT", ("ORIG", 'LLM fake'): 'LLM fake',
            ('LLM real', 'LLM fake'): 'LLM fake', ("CONCAT", 'LLM fake'): 'LLM fake'}


def kinds_of(df):
    lab = df["label"].to_numpy().astype(int)
    src = df["source"].astype(str).to_numpy()
    return np.where(lab == 0, np.where(src == "LLM", 'LLM real', "ORIG"),
                    np.where(src == "LLM", 'LLM fake', "CONCAT"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--probs_dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    kind = kinds_of(df)
    label = df["label"].to_numpy().astype(int)
    n_all = len(df)

    runs = defaultdict(dict)
    with open(args.index, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r.get("dataset") or "") != args.dataset or (r.get("status") or "") != "done":
                continue
            if r["arm"] in ARMS:
                runs[r["arm"]][int(r["seed"])] = r["dir"]

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "scope_note": 'All metrics use only the test-side mask (train/validation rows do not participate, avoiding inflated training-set numbers);'
                         'LLM-R: 796 entries in the full database, with the test side falling within a subset of them; give both numbers'}

    def test_mask(seed_probs):
        return seed_probs["mask_test"].astype(bool)

    # --- 1 796 LLM-R rows on their own line (test side) ---
    llm_r = np.where(kind == 'LLM real')[0]
    orig = np.where(kind == "ORIG")[0]
    llm_f = np.where(kind == 'LLM fake')[0]
    concat = np.where(kind == "CONCAT")[0]
    rows = {}
    for arm in ARMS:
        per_seed = []
        for seed, run_dir in sorted(runs.get(arm, {}).items()):
            pz = os.path.join(args.probs_dir, "%s_s%d.npz" % (arm, seed))
            if not os.path.exists(pz):
                continue
            d = np.load(pz, allow_pickle=False)
            te = test_mask(d)
            P = d["prob"].astype(np.float64)
            pred = (P > 0.5).astype(int)
            sel = lambda idx: idx[te[idx]]
            r_idx, o_idx, f_idx, c_idx = sel(llm_r), sel(orig), sel(llm_f), sel(concat)
            per_seed.append({
                "seed": seed,
                "n_llm_r_test": int(len(r_idx)), "n_orig_test": int(len(o_idx)),
                "llm_r_false_positive_rate": float((pred[r_idx] == 1).mean()),
                "orig_false_positive_rate": float((pred[o_idx] == 1).mean()),
                "llm_f_detection_rate": float((pred[f_idx] == 1).mean()),
                "concat_detection_rate": float((pred[c_idx] == 1).mean()),
                "auroc_llm_r_vs_llm_f": float(roc_auc_score(
                    np.r_[np.zeros(len(r_idx)), np.ones(len(f_idx))], np.r_[P[r_idx], P[f_idx]])),
            })
        if per_seed:
            agg = {k: float(np.mean([x[k] for x in per_seed]))
                   for k in per_seed[0] if not k.startswith("n_") and k != "seed"}
            agg["n_llm_r_test"] = int(per_seed[0]["n_llm_r_test"])
            agg["n_orig_test"] = int(per_seed[0]["n_orig_test"])
            agg["sd_llm_r_false_positive_rate"] = float(np.std(
                [x["llm_r_false_positive_rate"] for x in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0
            rows[arm] = {"n_seeds": len(per_seed), **agg, "per_seed": per_seed}
    out["llm_r_796"] = {
        "definition": 'label=0 and source=LLM simulated true reviews; false-positive rate = proportion wrongly flagged (test side)',
        "n_llm_r_all": int(len(llm_r)), "n_orig_all": int(len(orig)),
        "n_llm_f_all": int(len(llm_f)), "n_concat_all": int(len(concat)),
        "by_arm": rows,
    }
    print('== 1 LLM-R on its own row (test side, argmax criterion) ==')
    print("%-4s %6s %12s %12s %13s %13s" % ('Arm', "n_LLM-R", 'LLM-R fake judgment rate', 'ORIG false rate', 'LLM fake detection rate', 'CONCAT detection rate'))
    for arm in ARMS:
        if arm in rows:
            r = rows[arm]
            print("%-4s %6d %12.4f %12.4f %13.4f %13.4f" % (arm, r["n_llm_r_test"],
                  r["llm_r_false_positive_rate"], r["orig_false_positive_rate"],
                  r["llm_f_detection_rate"], r["concat_detection_rate"]))

    # --- 2 Recalculation of the 85.28 table from the early reply material ---
    # Earlier reply material wrote both "real opinion AUC" and "fake opinion AUC" as 85.28 (same number, likely swapped parameters or copy-paste).
    # This gives a recomputable basis: AUC for the four subset pairs (both positive=fake and positive=real) plus one-vs-rest for the two classes.
    tbl = {}
    for arm in ARMS:
        seeds = sorted(runs.get(arm, {}))
        if not seeds:
            continue
        pair_auc_pos_fake, pair_auc_pos_real, per_pair_n = {}, {}, {}
        ovr_real, ovr_fake = [], []
        for seed in seeds:
            pz = os.path.join(args.probs_dir, "%s_s%d.npz" % (arm, seed))
            if not os.path.exists(pz):
                continue
            d = np.load(pz, allow_pickle=False)
            te = d["mask_test"].astype(bool)
            P = d["prob"].astype(np.float64)
            for pos, neg in PAIRS:
                m = np.isin(kind, (pos, neg)) & te
                y = (kind[m] == POSITIVE[(pos, neg)]).astype(int)
                k = "%s_vs_%s" % (pos, neg)
                pair_auc_pos_fake.setdefault(k, []).append(float(roc_auc_score(y, P[m])))
                pair_auc_pos_real.setdefault(k, []).append(float(1.0 - roc_auc_score(y, P[m])))
                per_pair_n[k] = int(m.sum())
            # one-vs-rest (test side): true (ORIG) against all fakes; concatenated fakes against true
            m_r = np.isin(kind, ("ORIG", "CONCAT", 'LLM fake')) & te
            y_r = (kind[m_r] == "ORIG").astype(int)
            ovr_real.append(float(roc_auc_score(y_r, P[m_r])))
            m_f = np.isin(kind, ("ORIG", "CONCAT")) & te
            y_f = (kind[m_f] == "CONCAT").astype(int)
            ovr_fake.append(float(roc_auc_score(y_f, P[m_f])))
        tbl[arm] = {
            "n_seeds": len(seeds),
            "pair_auc_pos_fake": {k: {"mean": float(np.mean(v)),
                                      "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
                                  for k, v in pair_auc_pos_fake.items()},
            "pair_auc_pos_real": {k: {"mean": float(np.mean(v))} for k, v in pair_auc_pos_real.items()},
            "n_rows_per_pair": per_pair_n,
            "one_vs_rest_auroc_real": float(np.mean(ovr_real)),
            "one_vs_rest_auroc_concat_fake": float(np.mean(ovr_fake)),
        }
    out["reply_table_85_28_recomputed"] = {
        "note": ('Early reply materials wrote "real opinion AUC" and "fake opinion AUC" as the same 85.28; we recompute by a reproducible convention:'
                 'Four-pair subset AUC (positive class = fake) and two-class one-vs-rest. The definition corresponding to the number 85.28 cannot be reconstructed from the materials,'
                 'In the report, only report our scope and note the differences.'),
        "by_arm": tbl,
    }
    print()
    print('== 2 Recalculation of the 85.28 table from the early reply materials (positive class = fake; one-vs-rest) ==')
    for arm in ARMS:
        if arm in tbl:
            t = tbl[arm]
            print('  %-4s ORIG vs CONCAT %.4f | ORIG vs LLM fake %.4f | LLM real vs LLM fake %.4f | CONCAT vs LLM fake %.4f '
                  '| True one-vs-rest %.4f | Concatenated fake one-vs-rest %.4f'
                  % (arm, t["pair_auc_pos_fake"]["ORIG_vs_CONCAT"]["mean"],
                     t["pair_auc_pos_fake"]['ORIG_vs_LLM false']["mean"],
                     t["pair_auc_pos_fake"]['LLM real_vs_LLM fake']["mean"],
                     t["pair_auc_pos_fake"]['CONCAT_vs_LLM false']["mean"],
                     t["one_vs_rest_auroc_real"], t["one_vs_rest_auroc_concat_fake"]))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print('Write out %s' % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
