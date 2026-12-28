#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


METRICS = ["accuracy", "macro_f1", "micro_f1", "auroc", "precision", "recall", "fpr"]
BOOT_SEED = 20261216
BOOT_B = 1000


def metric_dict(y, prob, pred=None):
    y = np.asarray(y, dtype=np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    if prob.ndim == 2:
        score = prob[:, 1]
        if pred is None:
            pred = (score >= 0.5).astype(np.int64)
    else:
        score = prob
        if pred is None:
            pred = (score >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "auroc": float(roc_auc_score(y, score)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def mean_sd(vals):
    v = np.asarray(vals, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def load_predictions(run_dir):
    z = np.load(Path(run_dir) / "test_predictions.npz", allow_pickle=True)
    return {
        "review_uid": np.asarray(z["review_uid"]).astype(str),
        "label": z["label"].astype(np.int64),
        "logits": z["logits"].astype(np.float64),
        "prob": z["prob"].astype(np.float64),
    }


def fixed_seed_table(root, runs_root, manifest, out_dir):
    rows = []
    preds = {}
    for proto in ("A", "B"):
        preds[proto] = {}
        for seed in range(5):
            rd = runs_root / "main" / "fixed" / proto / f"seed{seed}"
            res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
            pz = load_predictions(rd)
            expected = set(manifest[(manifest["task"] == "fixed") & (manifest["protocol"] == proto) &
                                    manifest["included"] & manifest["use_for_test"]]["review_uid"])
            assert len(pz["review_uid"]) == len(expected) and set(pz["review_uid"]) == expected
            mm = metric_dict(pz["label"], pz["prob"], pred=pz["logits"].argmax(axis=1))
            for k in ("accuracy", "macro_f1", "micro_f1", "auroc"):
                assert abs(mm[k] - res["test"][k]) < 1e-9, (proto, seed, k, mm[k], res["test"][k])
            rows.append({"protocol": proto, "seed": seed, "best_epoch": res["best_epoch"],
                         "epochs_completed": res["epochs_completed"], "early_stop": res["early_stop"],
                         **mm})
            preds[proto][seed] = pz
    df = pd.DataFrame(rows).sort_values(["protocol", "seed"])
    df.to_csv(out_dir / "E8_main_fixed_per_seed.csv", index=False)
    return df, preds


def bootstrap_fixed(manifest, preds, out_dir):
    test = manifest[(manifest["task"] == "fixed") & (manifest["included"]) & (manifest["use_for_test"])]
    paper_array = sorted(test["paper_uid"].unique().tolist())
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(paper_array), size=(BOOT_B, len(paper_array)))
    boot = {}
    allvals = {"A": [], "B": []}
    for proto in ("A", "B"):
        sub = test[test["protocol"] == proto].sort_values(["review_uid"])
        uids = sub["review_uid"].tolist()
        y = sub["expert_label"].to_numpy(dtype=np.int64)
        rows_by_paper = {p: np.flatnonzero(sub["paper_uid"].to_numpy() == p) for p in paper_array}
        assert all(len(v) for v in rows_by_paper.values())
        vals = {m: [] for m in METRICS}
        for b in range(BOOT_B):
            idx = np.concatenate([rows_by_paper[paper_array[j]] for j in draws[b]])
            ms = []
            for seed in range(5):
                pz = preds[proto][seed]
                order = {u: i for i, u in enumerate(pz["review_uid"])}
                take = np.asarray([order[u] for u in uids])
                assert np.array_equal(pz["label"][take], y)
                mm = metric_dict(y[idx], pz["prob"][take][idx], pred=pz["logits"][take].argmax(axis=1)[idx])
                ms.append([mm[m] for m in METRICS])
            for j, m in enumerate(METRICS):
                vals[m].append(float(np.mean([ms[s][j] for s in range(5)])))
        for m in METRICS:
            a = np.asarray(vals[m], dtype=np.float64)
            boot[f"{proto}__{m}"] = a
            allvals[proto].append({"metric": m, "boot_mean": float(np.mean(a)),
                                   "ci_low": float(np.percentile(a, 2.5)),
                                   "ci_high": float(np.percentile(a, 97.5))})
    np.savez(out_dir / "E8_bootstrap_values.npz", **boot)
    return allvals


def cv_analysis(root, runs_root, manifest, out_dir):
    rows = []
    folded_preds = {}
    for fold in range(5):
        for proto in ("A", "B"):
            folded_preds[(fold, proto)] = {}
            for seed in range(5):
                rd = runs_root / "main" / f"fold{fold}" / proto / f"seed{seed}"
                res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
                pz = load_predictions(rd)
                expected = set(manifest[(manifest["task"] == "cv") & (manifest["fold"] == fold) &
                                        (manifest["protocol"] == proto) & manifest["included"] &
                                        manifest["use_for_test"]]["review_uid"])
                assert len(pz["review_uid"]) == len(expected) and set(pz["review_uid"]) == expected
                mm = metric_dict(pz["label"], pz["prob"], pred=pz["logits"].argmax(axis=1))
                for k in ("accuracy", "macro_f1", "micro_f1", "auroc"):
                    assert abs(mm[k] - res["test"][k]) < 1e-9
                rows.append({"fold": fold, "protocol": proto, "seed": seed,
                             "epochs_completed": res["epochs_completed"], "early_stop": res["early_stop"],
                             "best_epoch": res["best_epoch"],
                             **mm})
                folded_preds[(fold, proto)][seed] = pz
    per = pd.DataFrame(rows).sort_values(["protocol", "fold", "seed"])
    per.to_csv(out_dir / "E8_main_cv_per_seed.csv", index=False)

    # out-of-fold predictions, separately for each seed and protocol.
    oof_rows = []
    oof_preds = {}
    for proto in ("A", "B"):
        for seed in range(5):
            parts = [folded_preds[(fold, proto)][seed] for fold in range(5)]
            uid = np.concatenate([p["review_uid"] for p in parts])
            assert len(uid) == len(np.unique(uid)), (proto, seed, "duplicate OOF uid")
            y = np.concatenate([p["label"] for p in parts])
            prob = np.concatenate([p["prob"] for p in parts], axis=0)
            logits = np.concatenate([p["logits"] for p in parts], axis=0)
            mm = metric_dict(y, prob, pred=logits.argmax(axis=1))
            oof_rows.append({"protocol": proto, "seed": seed, **mm})
            oof_preds[(proto, seed)] = {"uid": uid, "label": y, "prob": prob, "logits": logits}
    oof = pd.DataFrame(oof_rows)
    oof.to_csv(out_dir / "E8_main_cv_oof_per_seed.csv", index=False)

    summary = []
    for proto in ("A", "B"):
        for m in METRICS:
            fmeans = []
            within = []
            for fold in range(5):
                x = per[(per.protocol == proto) & (per.fold == fold)][m].to_numpy()
                fmeans.append(float(x.mean()))
                within.append(float(x.std(ddof=1)))
            seedmeans = []
            for seed in range(5):
                x = per[(per.protocol == proto) & (per.seed == seed)][m].to_numpy()
                seedmeans.append(float(x.mean()))
            oofv = oof[oof.protocol == proto][m].to_numpy()
            summary.append({
                "protocol": proto, "metric": m,
                "fold_mean": float(np.mean(fmeans)),
                "sd_across_fold_means": float(np.std(fmeans, ddof=1)),
                "seed_mean": float(np.mean(seedmeans)),
                "sd_across_seed_means": float(np.std(seedmeans, ddof=1)),
                "mean_within_fold_seed_sd": float(np.mean(within)),
                "oof_mean": float(np.mean(oofv)),
                "oof_sd": float(np.std(oofv, ddof=1)),
                "oof_n": int(oof[oof.protocol == proto]["n"].iloc[0]),
            })
    pd.DataFrame(summary).to_csv(out_dir / "E8_main_cv_summary.csv", index=False)
    return per, oof


def cv_fold_counts(manifest, out_dir):
    rows = []
    for fold in range(5):
        for proto in ("A", "B"):
            s = manifest[(manifest.task == "cv") & (manifest.fold == fold) &
                         (manifest.protocol == proto) & manifest.included]
            for split in ("train", "val", "test"):
                ss = s[s.natural_split == split]
                rows.append({"fold": fold, "protocol": proto, "split": split, "papers": int(ss.paper_uid.nunique()),
                             "reviews": int(len(ss)), "positive": int(ss.expert_label.sum()),
                             "negative": int((ss.expert_label == 0).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "E8_cv_counts.csv", index=False)
    return out


def target_only_analysis(root, runs_root, manifest, out_dir, fixed_df):
    rows = []
    preds = {"A": {}, "B": {}}
    for proto in ("A", "B"):
        for seed in range(5):
            rd = runs_root / "target_only" / "fixed" / proto / f"seed{seed}"
            res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
            pz = load_predictions(rd)
            mm = metric_dict(pz["label"], pz["prob"], pred=pz["logits"].argmax(axis=1))
            rows.append({"protocol": proto, "seed": seed, "best_epoch": res["best_epoch"],
                         "epochs_completed": res["epochs_completed"], "early_stop": res["early_stop"], **mm})
            preds[proto][seed] = pz
    df = pd.DataFrame(rows).sort_values(["protocol", "seed"])
    df.to_csv(out_dir / "E8_target_only_per_seed.csv", index=False)
    return df, preds


def zero_shot_analysis(root, manifest, out_dir):
    e7 = np.load(root / 'Paper revision' / 'Stage 1' / "E7" / "results" / "E7_external_m4_predictions.npz", allow_pickle=True)
    e7man = pd.read_csv(root / 'Paper revision' / 'Stage 1' / "E7" / "results" / "E7_external_manifest.csv")
    # node_id in the E7 prediction file indexes the E7 manifest row order.
    order = e7["node_id"].astype(np.int64)
    assert np.array_equal(order, np.arange(380))
    uid_all = e7man["review_uid"].astype(str).to_numpy()
    assert np.array_equal(e7["labels"].astype(np.int64), e7man["expert_label"].to_numpy(dtype=np.int64))
    fixed = manifest[(manifest.task == "fixed") & (manifest.included) & manifest.use_for_test]
    rows = []
    for proto in ("A", "B"):
        sub = fixed[fixed.protocol == proto].sort_values("review_uid")
        take = np.asarray([np.where(uid_all == u)[0][0] for u in sub.review_uid])
        for seed in range(5):
            mm = metric_dict(sub.expert_label.to_numpy(), e7["prob"][seed, take],
                             pred=e7["logits"][seed, take].argmax(axis=1))
            rows.append({"protocol": proto, "seed": seed, **mm})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "E8_zero_shot_per_seed.csv", index=False)
    return df


def summarize_family(df, family, out_dir, boot_by_metric=None):
    rows = []
    for (proto), g in df.groupby("protocol"):
        for m in METRICS:
            vals = g[m].to_numpy(dtype=np.float64)
            r = {"family": family, "protocol": proto, "metric": m,
                 "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
                 "n_seeds": int(len(vals))}
            if boot_by_metric is not None:
                bm = boot_by_metric.get(proto, {})
                if m in bm:
                    r.update(bm[m])
            rows.append(r)
    out = pd.DataFrame(rows)
    name = f"E8_summary_{family}.csv"
    # Summary is kept in JSON and combined CSV; avoid overwriting E8_summary_fixed.csv naming.
    out.to_csv(out_dir / name, index=False)
    return out


def write_long_predictions(root, runs_root, manifest, out_dir):
    rows = []
    for proto in ("A", "B"):
        for seed in range(5):
            rd = runs_root / "main" / "fixed" / proto / f"seed{seed}"
            p = load_predictions(rd)
            for i in range(len(p["review_uid"])):
                rows.append({"family": "main_fixed", "context": "fixed", "fold": -1,
                             "protocol": proto, "seed": seed, "review_uid": str(p["review_uid"][i]),
                             "label": int(p["label"][i]), "logit0": float(p["logits"][i, 0]),
                             "logit1": float(p["logits"][i, 1]), "prob1": float(p["prob"][i, 1]),
                             "pred": int(np.argmax(p["logits"][i]))})
    for fold in range(5):
        for proto in ("A", "B"):
            for seed in range(5):
                rd = runs_root / "main" / f"fold{fold}" / proto / f"seed{seed}"
                p = load_predictions(rd)
                for i in range(len(p["review_uid"])):
                    rows.append({"family": "main_cv", "context": f"fold{fold}", "fold": fold,
                                 "protocol": proto, "seed": seed, "review_uid": str(p["review_uid"][i]),
                                 "label": int(p["label"][i]), "logit0": float(p["logits"][i, 0]),
                                 "logit1": float(p["logits"][i, 1]), "prob1": float(p["prob"][i, 1]),
                                 "pred": int(np.argmax(p["logits"][i]))})
    for proto in ("A", "B"):
        for seed in range(5):
            rd = runs_root / "target_only" / "fixed" / proto / f"seed{seed}"
            p = load_predictions(rd)
            for i in range(len(p["review_uid"])):
                rows.append({"family": "target_only", "context": "fixed", "fold": -1,
                             "protocol": proto, "seed": seed, "review_uid": str(p["review_uid"][i]),
                             "label": int(p["label"][i]), "logit0": float(p["logits"][i, 0]),
                             "logit1": float(p["logits"][i, 1]), "prob1": float(p["prob"][i, 1]),
                             "pred": int(np.argmax(p["logits"][i]))})
    e7 = np.load(root / 'Paper revision' / 'Stage 1' / "E7" / "results" / "E7_external_m4_predictions.npz", allow_pickle=True)
    e7man = pd.read_csv(root / 'Paper revision' / 'Stage 1' / "E7" / "results" / "E7_external_manifest.csv")
    uid_all = e7man["review_uid"].astype(str).to_numpy()
    fixed = manifest[(manifest["task"] == "fixed") & manifest["included"] & manifest.use_for_test]
    for proto in ("A", "B"):
        sub = fixed[fixed.protocol == proto].sort_values("review_uid")
        take = np.asarray([np.where(uid_all == u)[0][0] for u in sub.review_uid])
        for seed in range(5):
            for i, uid in enumerate(sub.review_uid):
                j = take[i]
                rows.append({"family": "zero_shot", "context": "fixed", "fold": -1,
                             "protocol": proto, "seed": seed, "review_uid": str(uid),
                             "label": int(e7["labels"][j]), "logit0": float(e7["logits"][seed, j, 0]),
                             "logit1": float(e7["logits"][seed, j, 1]),
                             "prob1": float(e7["prob"][seed, j, 1]),
                             "pred": int(np.argmax(e7["logits"][seed, j]))})
    pd.DataFrame(rows).to_csv(out_dir / "E8_predictions_long.csv.gz", index=False, compression="gzip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default="/workspace/trustreview")
    args = ap.parse_args()
    repo = Path(args.repo_root)
    root = repo / 'Paper revision' / 'Stage 2' / "E8"
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(root / "data" / "E8_assignment_manifest.csv")
    runs_root = root / "runs"
    fixed_df, fixed_preds = fixed_seed_table(root, runs_root, manifest, out_dir)
    # Bootstrap requires all protocols and seeds to have finished.
    boot = bootstrap_fixed(manifest, fixed_preds, out_dir)
    boot_by_metric = {}
    for proto in ("A", "B"):
        boot_by_metric[proto] = {v["metric"]: v for v in boot[proto]}
        for v in boot[proto]:
            key = f"{proto}__{v['metric']}"
            boot_by_metric[proto][v["metric"]]["ci_low"] = v["ci_low"]
    summarize_family(fixed_df, "fixed", out_dir, boot_by_metric)

    per_cv, oof = cv_analysis(root, runs_root, manifest, out_dir)
    cv_fold_counts(manifest, out_dir)
    to_df, to_preds = target_only_analysis(root, runs_root, manifest, out_dir, fixed_df)
    summarize_family(to_df, "target_only", out_dir)
    zs = zero_shot_analysis(repo, manifest, out_dir)
    summarize_family(zs, "zero_shot", out_dir)
    all_metrics = []
    for name, df in [("fixed", fixed_df), ("target_only", to_df), ("zero_shot", zs)]:
        for (proto), g in df.groupby("protocol"):
            for m in ("accuracy", "macro_f1", "auroc"):
                v = g[m].to_numpy()
                all_metrics.append({"family": name, "protocol": proto, "metric": m,
                                    "mean": float(v.mean()), "sd": float(v.std(ddof=1))})
    pd.DataFrame(all_metrics).to_csv(out_dir / "E8_main_metrics_summary.csv", index=False)
    write_long_predictions(repo, runs_root, manifest, out_dir)
    print("E8_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
