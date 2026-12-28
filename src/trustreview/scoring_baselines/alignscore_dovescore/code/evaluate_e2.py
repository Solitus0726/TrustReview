#!/usr/bin/env python3
import csv
import os
import sys
from pathlib import Path

import numpy as np

E2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E2_ROOT.parent))
import baseline_common as bc


def by_id(rows):
    return {int(r["row_id"]): r for r in rows}


def main():
    lock = bc.read_json(E2_ROOT / "results" / "thresholds_lock.json")
    t = float(lock["threshold"])
    val_inputs = bc.load_inputs("validation")
    test_inputs = bc.load_inputs("test")
    with open(E2_ROOT / "scores" / "alignscore_validation.csv", "r", encoding="utf-8", newline="") as f:
        vrows = by_id(list(csv.DictReader(f)))
    with open(E2_ROOT / "scores" / "alignscore_test.csv", "r", encoding="utf-8", newline="") as f:
        rows = sorted(list(csv.DictReader(f)), key=lambda r: int(r["row_id"]))
    if bc.sha256_file(E2_ROOT / "scores" / "alignscore_validation.csv") != lock["scores_sha256"]:
        raise ValueError("validation scores hash does not match threshold lock")
    ids = [r["row_id"] for r in rows]
    if sorted(map(int, ids)) != sorted(r["row_id"] for r in test_inputs) or len(ids) != len(set(ids)):
        raise ValueError("test scores do not align with fixed test rows")
    for r in rows:
        if r["Paper_id"] != by_id(test_inputs)[int(r["row_id"])]["Paper_id"]:
            raise ValueError("Paper_id mismatch")
    labels = [r["label"] for r in test_inputs]
    scores = [float(r["fake_score"]) for r in rows]
    raw = [float(r["raw_consistency"]) for r in rows]
    for f, b in zip(scores, raw):
        if abs((1.0 - b) - f) > 1e-12:
            raise ValueError("fake_score != 1 - raw_consistency")
    for r in rows:
        if "label" in r:
            raise ValueError("score file should not contain label")
    val_scores = [float(vrows[r["row_id"]]["fake_score"]) for r in val_inputs]
    val_labels = [r["label"] for r in val_inputs]
    vm = bc.metrics_at_threshold(val_labels, val_scores, t)
    tm = bc.metrics_at_threshold(labels, scores, t)
    pred = [1 if float(s) >= t else 0 for s in scores]
    pred_path = E2_ROOT / "results" / "test_predictions_alignscore.csv"
    bc.write_csv(pred_path, ["row_id", "label", "raw_consistency", "fake_score", "threshold", "pred"], [{"row_id": r["row_id"], "label": x["label"], "raw_consistency": r["raw_consistency"], "fake_score": r["fake_score"], "threshold": repr(t), "pred": p} for r, x, p in zip(rows, test_inputs, pred)])

    # One deterministic set of 1,000 paper-cluster resamples shared by E2, E3 and M4 differences.
    weights, papers = bc.bootstrap_weights(test_inputs)
    meta = {"seed": bc.BOOTSTRAP_SEED, "reps": bc.BOOTSTRAP_REPS, "n_test_reviews": len(test_inputs), "n_test_papers": len(papers), "paper_ids_sha256": __import__("hashlib").sha256("\n".join(papers).encode()).hexdigest(), "method": "resample 435 test papers with replacement; all reviews of a sampled paper enter its cluster; weight = occurrence count", "weights_sha256": None}
    npz_path = E2_ROOT / "results" / "bootstrap_test_weights.npz"
    np.savez_compressed(npz_path, weights=weights, paper_ids=np.asarray(papers), row_ids=np.asarray([r["row_id"] for r in test_inputs]), seed=np.asarray(bc.BOOTSTRAP_SEED), reps=np.asarray(bc.BOOTSTRAP_REPS))
    meta["weights_sha256"] = bc.sha256_file(npz_path)
    bc.write_json(E2_ROOT / "results" / "bootstrap_test_weights_meta.json", meta)

    bs = bc.bootstrap_single(labels, scores, t, weights)
    ci_rows = []
    ci = {}
    for name in ("macro_f1", "accuracy", "auroc"):
        arr = np.asarray(bs[name], dtype=np.float64)
        valid = arr[np.isfinite(arr)]
        lo, hi = np.quantile(valid, [0.025, 0.975])
        ci[name] = {"point": float(tm[name]), "ci_low": float(lo), "ci_high": float(hi), "valid_replicates": int(len(valid))}
        ci_rows.append({"method": "alignscore_large", "metric": name, **ci[name]})
    bc.write_csv(E2_ROOT / "results" / "test_metric_ci.csv", ["method", "metric", "point", "ci_low", "ci_high", "valid_replicates"], ci_rows)
    main_rows = [{"method": "AlignScore-large", "checkpoint": "yzha/AlignScore@8509e78", "metric": "Macro-F1", "estimate_ci95": f"{ci['macro_f1']['point']:.4f} [{ci['macro_f1']['ci_low']:.4f}, {ci['macro_f1']['ci_high']:.4f}]", "point": ci["macro_f1"]["point"], "ci_low": ci["macro_f1"]["ci_low"], "ci_high": ci["macro_f1"]["ci_high"]},
                 {"method": "AlignScore-large", "checkpoint": "yzha/AlignScore@8509e78", "metric": "Accuracy", "estimate_ci95": f"{ci['accuracy']['point']:.4f} [{ci['accuracy']['ci_low']:.4f}, {ci['accuracy']['ci_high']:.4f}]", "point": ci["accuracy"]["point"], "ci_low": ci["accuracy"]["ci_low"], "ci_high": ci["accuracy"]["ci_high"]},
                 {"method": "AlignScore-large", "checkpoint": "yzha/AlignScore@8509e78", "metric": "AUROC", "estimate_ci95": f"{ci['auroc']['point']:.4f} [{ci['auroc']['ci_low']:.4f}, {ci['auroc']['ci_high']:.4f}]", "point": ci["auroc"]["point"], "ci_low": ci["auroc"]["ci_low"], "ci_high": ci["auroc"]["ci_high"]}]
    bc.write_csv(E2_ROOT / "results" / "E2_main_table.csv", ["method", "checkpoint", "metric", "estimate_ci95", "point", "ci_low", "ci_high"], main_rows)
    summary = {"method": "AlignScore-large", "repo_id": "yzha/AlignScore", "revision": "8509e78d25bb914939fc585c626500c9b2944249", "evaluation_mode": "nli_sp", "threshold": t, "validation_metrics": vm, "test_metrics": tm, "test_confidence_intervals": ci, "bootstrap": meta, "n_validation": len(val_inputs), "n_test": len(test_inputs), "n_validation_windows": None, "score_range": [float(min(raw)), float(max(raw))], "threshold_lock_sha256": bc.sha256_file(E2_ROOT / "results" / "thresholds_lock.json")}
    bc.write_json(E2_ROOT / "results" / "E2_summary.json", summary)
    report = [
        "# E2 实验结果：AlignScore 阶段", "",
        "本文件记录已完成的 AlignScore-large 冻结 nli_sp 正式结果。DoveScore 的旧 API 快照下线后，项目组已批准改用 DeepSeek 官方 API 的 `deepseek-flash`（当前服务版本 DeepSeek-V4.1-Flash-1214）。DoveScore 已完成官方代码核对、接口冒烟与 validation 工程 pilot，记录见 `E2_dovescore_api_pilot.md`。DoveScore 正式全量评分尚未执行，DoveScore 未写入本阶段正式主表。", "",
        "| 方法 | validation 阈值 | Macro-F1（95% 区间） | Accuracy（95% 区间） | AUROC（95% 区间） |",
        "|---|---:|---:|---:|---:|",
        f"| AlignScore-large（nli_sp） | {t:.8f} | {ci['macro_f1']['point']:.4f} [{ci['macro_f1']['ci_low']:.4f}, {ci['macro_f1']['ci_high']:.4f}] | {ci['accuracy']['point']:.4f} [{ci['accuracy']['ci_low']:.4f}, {ci['accuracy']['ci_high']:.4f}] | {ci['auroc']['point']:.4f} [{ci['auroc']['ci_low']:.4f}, {ci['auroc']['ci_high']:.4f}] |",
        "", "test n=2067。区间为按 435 篇论文聚类、1000 次有放回重采样的 percentile 95% 区间，固定 validation 阈值。冻结评分单次点估计，没有训练 seed 方差。", "",
        "## Validation 选阈值", "", f"validation n=2051，Macro-F1={vm['macro_f1']:.6f}，Accuracy={vm['accuracy']:.6f}，AUROC={vm['auroc']:.6f}，判假率={vm['pred_fake_rate']:.6f}。规则为最大化 Macro-F1，Accuracy 破并列，再取更大阈值。候选与混淆计数见 validation_threshold_curve.csv，锁定记录见 thresholds_lock.json。", "",
        "## 说明", "", "本表的 M4 差值及统一 m=15 Holm 比较在 E3 汇总产物中，不在 E2 单独做 m=3 校正。DoveScore 恢复完成后将作为另一行进入 E2 正式主表，并使用独立预声明的新三项 family，不复用或改动 E3 已锁定的 m=15。", ""]
    (E2_ROOT / "results" / "E2_report.md").write_text("\n".join(report), encoding="utf-8", newline="\n")
    print("E2_EVAL_OK", {k: round(ci[k]["point"], 6) for k in ci}, "threshold", t, flush=True)


if __name__ == "__main__":
    main()
