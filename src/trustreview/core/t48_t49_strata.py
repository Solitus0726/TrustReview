# T4.8 + T4.9：分层/论文内 AUROC/覆盖率 与 最小可检测效应（MDE）。
# 两者都是**零重训**，全部从存档预测与 val 概率缓存补算（方案 §5 的 T4.8/T4.9）。
#   T4.8：venue×year 分层成绩、论文内 AUROC、跨 venue/跨年用同一个验证集阈值（阈值漂移诊断）、
#         "只有 1 条评审的论文"占比与这些行的性能。
#         口径要求：阈值漂移只作诊断，不得进主表；差异明显时报"需按 venue 重新校准"。
#   T4.9：按论文 cluster bootstrap 的区间宽度算分型子集的 MDE = (z_{0.975}+z_{0.84}) × SE ≈ 2.8 × SE，
#         SE 由区间半宽 / 1.96 得到。区间跨 0 的结论不得写成"更好"。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python t48_t49_strata.py --dataset all_2type_paper --out ~/trustreview/results/t48_t49.json

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score

COLS_M4 = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"
Z = (1.959964 + 0.8416212)          # 双侧 α=0.05、power=0.8
# **必须查全部 7 个旋钮**：只查 lr/hidden 会把 48 个超参网格 run 当成基准档
# （它们各自只偏离一个旋钮；这个坑在 T3.6 的重画素材里踩过一次）
BASE_KNOBS = {"lr": 0.005, "hidden_dim": 64, "n_layers": 2, "dropout": 0.5,
              "weight_decay": 0.001, "batch_size": 128, "max_mp_length": 4}


def m4_dirs(save_root, dataset):
    out = []
    for d in sorted(glob.glob(os.path.join(save_root, dataset, "*"))):
        ra, rt = os.path.join(d, "run_args.json"), os.path.join(d, "result.txt")
        if not (os.path.exists(ra) and os.path.exists(rt)):
            continue
        a = json.load(open(ra, encoding="utf-8"))
        if os.path.basename(str(a.get("edge_feature") or "")) != "feat_all.npz":
            continue
        if (a.get("edge_feature_cols") or "") != COLS_M4:
            continue
        if int(a.get("patience", 50)) != 50:
            continue
        off = False
        for k, v in BASE_KNOBS.items():
            try:
                if abs(float(a.get(k)) - float(v)) > 1e-9:
                    off = True
                    break
            except (TypeError, ValueError):
                off = True
                break
        if off:
            continue
        out.append((int(a.get("seed", -1)), d))
    # 按 seed 去重：同一 seed 的主表 M4 可能有多份（P2 主表与 T1.3 各一份），
    # 不去重会把 seeds 0/1/2 算两遍（实测 13 个 run 里就有 0,0,1,1,2,2）。保留目录号最小的那份。
    # 注意：目录名必须按**整数**比较——按路径字符串排会把 "137" 排在 "15" 前面，选错批次。
    seen, dedup = set(), []
    for seed, d in sorted(out, key=lambda x: (x[0], int(os.path.basename(x[1])))):
        if seed in seen:
            continue
        seen.add(seed)
        dedup.append((seed, d))
    return dedup


def boot_ci(y, p, groups, n_boot=1000, seed=0):
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    v = np.array(vals)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi), float(np.mean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--save_root", default="saves/MECCH")
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--val_probs", default=os.path.expanduser("~/trustreview/results/p2_probs"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    paper_of_row = {i: p for i, p in enumerate(df["Paper_id"].tolist())}
    src_of_row = {i: s for i, s in enumerate(df["source"].astype(str).tolist())}
    lab_of_row = {i: int(v) for i, v in enumerate(df["label"].tolist())}
    venue_of_paper = {p: p.split("_")[0] for p in df.Paper_id.unique()}
    year_of_paper = {p: p.split("_")[0][-4:] for p in df.Paper_id.unique()}

    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    row_of_node = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    # p2_probs 的 prob 是按**节点下标**存的（没存 row_id），这里必须确认节点下标与 CSV 行号一致
    assert np.array_equal(row_of_node, np.arange(len(row_of_node))), \
        "主图评审节点下标与 CSV 行号不一致，按行号取 venue 会错位"

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "note": "T4.8/T4.9；零重训，全部由存档预测与 val 概率补算"}
    runs = m4_dirs(args.save_root, args.dataset)
    print("M4 基准档 run：%d 个（seeds %s）" % (len(runs), [s for s, _ in runs]))

    # ---------- T4.8 ----------
    t48 = {"per_seed": [], "venue_year": {}, "within_paper": {}, "coverage": {}}
    venue_acc = defaultdict(list)
    within_auc_all = []
    one_review_rows, one_review_hit = 0, []
    thr_list = []
    op = defaultdict(list)
    for seed, d in runs:
        z = np.load(os.path.join(d, "test_predictions.npz"), allow_pickle=False)
        nid, prob, label = z["node_id"].astype(np.int64), z["prob"][:, 1].astype(np.float64), z["label"].ravel().astype(np.int64)
        rows = row_of_node[nid]
        papers = np.array([paper_of_row[int(r)] for r in rows])
        venues = np.array([venue_of_paper[p] for p in papers])
        years = np.array([year_of_paper[p] for p in papers])
        # 验证集阈值（若该 seed 的 val 概率在）
        vp = os.path.join(args.val_probs, "M4_s%d.npz" % seed)
        thr = None
        if os.path.exists(vp):
            vz = np.load(vp, allow_pickle=False)
            vprob = vz["prob"][:, 1].astype(np.float64) if vz["prob"].ndim == 2 else vz["prob"].astype(np.float64)
            vlab = vz["label"].ravel().astype(np.int64)
            cand = np.linspace(0.05, 0.95, 91)
            accs = [accuracy_score(vlab, (vprob >= t).astype(int)) for t in cand]
            thr = float(cand[int(np.argmax(accs))])
            thr_list.append(thr)
        rec = {"seed": seed, "dir": d, "acc": round(float(accuracy_score(label, (prob >= 0.5).astype(int))), 6),
               "auroc": round(float(roc_auc_score(label, prob)), 6), "val_thr": thr}
        if thr is not None:
            rec["acc_at_val_thr"] = round(float(accuracy_score(label, (prob >= thr).astype(int))), 6)
        t48["per_seed"].append(rec)
        # §5.6 的 PPV 讨论输入：验证集阈值这个工作点上的 TPR/FPR（整体与两个来源子集，子集口径与 T4.9 的分型对一致）
        if thr is not None:
            pred = (prob >= thr).astype(int)
            srcs = np.array([src_of_row[int(r)] for r in rows])

            def op_of(m):
                if int(m.sum()) == 0 or len(np.unique(label[m])) < 2:
                    return None
                return {"n": int(m.sum()),
                        "tpr": round(float((pred[m][label[m] == 1] == 1).mean()), 6),
                        "fpr": round(float((pred[m][label[m] == 0] == 1).mean()), 6)}

            op["all"].append(op_of(np.ones(len(label), bool)))
            op["orig_vs_concat"].append(op_of((srcs == "original_review") | (srcs == "concatenate")))
            op["llm"].append(op_of(srcs == "LLM"))
        for v in np.unique(venues):
            m = venues == v
            if len(np.unique(label[m])) < 2:
                continue
            venue_acc[("%s|%s" % (v, years[m][0]))].append(roc_auc_score(label[m], prob[m]))
        # 论文内 AUROC：同篇测试侧同时有两类的论文
        for p in np.unique(papers):
            m = papers == p
            if len(np.unique(label[m])) == 2:
                within_auc_all.append(float(roc_auc_score(label[m], prob[m])))
            if m.sum() == 1:
                one_review_rows += 1
                one_review_hit.append(int((prob[m] >= 0.5).astype(int)[0] == label[m][0]))
    for k, v in sorted(venue_acc.items()):
        t48["venue_year"][k] = {"n_seed": len(v), "auroc_mean": round(float(np.mean(v)), 6),
                                "auroc_sd": round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else None}
    t48["within_paper"] = {"n_paper_seed_obs": len(within_auc_all),
                           "auroc_mean": round(float(np.mean(within_auc_all)), 6),
                           "auroc_sd": round(float(np.std(within_auc_all, ddof=1)), 6)}
    t48["coverage"] = {"n_papers": int(df.Paper_id.nunique()),
                       "n_papers_one_review": int((df.groupby("Paper_id").size() == 1).sum()),
                       "one_review_rows_over_all_runs": int(one_review_rows),
                       "one_review_acc": round(float(np.mean(one_review_hit)), 6) if one_review_hit else None,
                       "val_thr_mean": round(float(np.mean(thr_list)), 6) if thr_list else None,
                       "val_thr_sd": round(float(np.std(thr_list, ddof=1)), 6) if len(thr_list) > 1 else None}

    # ---------- T4.8 附加：阈值漂移诊断（方案 §5 T4.8 要求；**只作诊断，不进主表口径**） ----------
    # 做法：在每个 venue×year 档内部各自用"该档的验证集行"选阈值，与全局验证集阈值比较；
    # 再看把全局阈值换成档内阈值后，该档测试集准确率怎么变。差异明显就报"需按 venue 重新校准"。
    MIN_VAL_ROWS = 100
    cand = np.linspace(0.05, 0.95, 91)
    drift_val = defaultdict(list)
    impact = []
    for seed, d in runs:
        vp = os.path.join(args.val_probs, "M4_s%d.npz" % seed)
        if not os.path.exists(vp):
            continue
        vz = np.load(vp, allow_pickle=False)
        vprob = vz["prob"][:, 1].astype(np.float64) if vz["prob"].ndim == 2 else vz["prob"].astype(np.float64)
        vlab = vz["label"].ravel().astype(np.int64)
        vmask = vz["mask_val"].astype(bool)
        gthr = next((r["val_thr"] for r in t48["per_seed"] if r["seed"] == seed), None)
        if gthr is None:
            continue
        vp_, vl_ = vprob[vmask], vlab[vmask]
        vk = np.array([("%s|%s" % (venue_of_paper[paper_of_row[int(r)]],
                                   year_of_paper[paper_of_row[int(r)]])) for r in row_of_node[vmask]])
        tz = t48["per_seed"][[r["seed"] for r in t48["per_seed"]].index(seed)]
        tacc_global = tz.get("acc_at_val_thr")
        for k in np.unique(vk):
            m = vk == k
            if int(m.sum()) < MIN_VAL_ROWS or len(np.unique(vl_[m])) < 2:
                continue
            accs = [accuracy_score(vl_[m], (vp_[m] >= t).astype(int)) for t in cand]
            sth = float(cand[int(np.argmax(accs))])
            drift_val[k].append(sth)
            if tacc_global is not None:
                z = np.load(os.path.join(d, "test_predictions.npz"), allow_pickle=False)
                nid = z["node_id"].astype(np.int64)
                prob = z["prob"][:, 1].astype(np.float64)
                label = z["label"].ravel().astype(np.int64)
                tk = np.array([("%s|%s" % (venue_of_paper[paper_of_row[int(r)]],
                                           year_of_paper[paper_of_row[int(r)]])) for r in row_of_node[nid]])
                tm = tk == k
                if tm.sum() >= 30 and len(np.unique(label[tm])) == 2:
                    impact.append({"venue_year": k, "n_test": int(tm.sum()),
                                   "acc_global_thr": float(accuracy_score(label[tm], (prob[tm] >= gthr).astype(int))),
                                   "acc_stratum_thr": float(accuracy_score(label[tm], (prob[tm] >= sth).astype(int)))})
    if drift_val:
        per = {k: {"n_seed": len(v), "thr_mean": round(float(np.mean(v)), 6),
                   "thr_sd": round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else None,
                   "thr_min": round(float(np.min(v)), 6), "thr_max": round(float(np.max(v)), 6)}
               for k, v in sorted(drift_val.items())}
        allth = [x for v in drift_val.values() for x in v]
        byv = defaultdict(list)
        for x in impact:
            byv[x["venue_year"]].append(x)
        t48["threshold_drift"] = {
            "per_venue_year": per,
            "global_val_thr_mean": t48["coverage"]["val_thr_mean"],
            "range_across_strata": [round(float(np.min(allth)), 6), round(float(np.max(allth)), 6)],
            "spread_across_strata": round(float(np.max(allth) - np.min(allth)), 6),
            "impact_of_using_stratum_thr": {k: {
                "n_test": v[0]["n_test"],
                "acc_global_thr_mean": round(float(np.mean([x["acc_global_thr"] for x in v])), 6),
                "acc_stratum_thr_mean": round(float(np.mean([x["acc_stratum_thr"] for x in v])), 6),
                "delta_acc_mean": round(float(np.mean([x["acc_stratum_thr"] - x["acc_global_thr"] for x in v])), 6)}
                for k, v in sorted(byv.items())},
            "min_val_rows_per_stratum": MIN_VAL_ROWS,
            "note": "只作诊断：档内阈值与全局阈值差多少、换成档内阈值测试准确率变多少；"
                    "**不得进主表口径**（主表统一用全局验证集阈值）"}
    out["T4_8"] = t48

    # ---------- T4.8 附加：供 §5.6 的 PPV 讨论用的工作点与先验（PPV 曲线本身归 §5.6/P5） ----------
    n_lab1 = int((df["label"].astype(int) == 1).sum())
    ppv = {"operating_point_at_val_thr": {}, "corpus_prior": {
        "n_rows": int(len(df)), "n_fake": n_lab1, "prevalence": round(n_lab1 / len(df), 6),
        "note": "全库先验；测试侧各子集的先验不同，PPV 曲线要按子集分别给"},
        "coverage_input": {"n_papers": int(df.Paper_id.nunique()),
                           "papers_with_single_review": int((df.groupby("Paper_id").size() == 1).sum()),
                           "note": "只有 1 条评审的投稿会让论文内一致性线索全部失效（z 记 0），部署时需先判可否处理"}}
    for k, v in op.items():
        v = [x for x in v if x]
        if not v:
            continue
        ppv["operating_point_at_val_thr"][k] = {
            "n": v[0]["n"], "n_seed": len(v),
            "tpr_mean": round(float(np.mean([x["tpr"] for x in v])), 6),
            "fpr_mean": round(float(np.mean([x["fpr"] for x in v])), 6),
            "tpr_sd": round(float(np.std([x["tpr"] for x in v], ddof=1)), 6) if len(v) > 1 else None,
            "fpr_sd": round(float(np.std([x["fpr"] for x in v], ddof=1)), 6) if len(v) > 1 else None}
    ppv["note"] = ("工作点 = 各 seed 自己在验证集上选定的阈值；TPR/FPR 在测试侧算。"
                   "子集口径与 T4.9 的分型对一致（orig_vs_concat = 原始真+跨论文拼接，llm = LLM 真+LLM 假）。"
                   "**PPV 曲线本身是 §5.6/P5 的交付物**，这里只备输入。")
    t48["ppv_inputs"] = ppv
    for k, v in ppv["operating_point_at_val_thr"].items():
        print("  [PPV 输入] %-14s n=%-5d TPR %.4f  FPR %.4f" % (k, v["n"], v["tpr_mean"], v["fpr_mean"]))
    print("  venue×year %d 档；论文内 AUROC %.4f（n=%d）；1 条评审的论文 %d 篇；用 run 记的 1 条评审行 %d，命中率 %s"
          % (len(t48["venue_year"]), t48["within_paper"]["auroc_mean"], t48["within_paper"]["n_paper_seed_obs"],
             t48["coverage"]["n_papers_one_review"], one_review_rows, t48["coverage"]["one_review_acc"]))

    # ---------- T4.9：分型对的 MDE ----------
    # 口径与 p2_stats.py 一致：**每个 replicate 内逐 seed 重算 AUROC 再平均**，
    # 否则区间只含"论文重采样"一个方差源、不含种子方差，MDE 会偏小。
    preds = []
    for seed, d in runs:
        z = np.load(os.path.join(d, "test_predictions.npz"), allow_pickle=False)
        preds.append((z["node_id"].astype(np.int64), z["prob"][:, 1].astype(np.float64),
                      z["label"].ravel().astype(np.int64)))
    nid0, _, lab0 = preds[0]
    for nid_k, _, lab_k in preds[1:]:
        if not (np.array_equal(nid0, nid_k) and np.array_equal(lab0, lab_k)):
            raise SystemExit("各 seed 的测试集节点/标签不一致，无法跨 seed 平均")
    rows0 = row_of_node[nid0]
    src0 = np.array([src_of_row[int(r)] for r in rows0])
    grp0 = np.array([paper_of_row[int(r)] for r in rows0])

    orig = src0 == "original_review"
    conc = src0 == "concatenate"
    llmf = (src0 == "LLM") & (lab0 == 1)
    llmr = (src0 == "LLM") & (lab0 == 0)
    pair_specs = [
        ("ORIG vs CONCAT", orig | conc, conc, "CONCAT（拼接假）"),
        ("ORIG vs LLM-F", orig | llmf, llmf, "LLM-F（LLM 造假）"),
        ("LLM-R vs LLM-F", llmr | llmf, llmf, "LLM-F（LLM 造假）"),
        ("CONCAT vs LLM-F", conc | llmf, llmf, "LLM-F（LLM 造假）"),
    ]
    t49 = {}
    for name, m, pos_m, pos_name in pair_specs:
        if m.sum() < 30:
            t49[name] = {"n": int(m.sum()), "status": "样本不足"}
            continue
        y = pos_m[m].astype(np.int64)
        g = grp0[m]
        if len(np.unique(y)) < 2:
            t49[name] = {"n": int(m.sum()), "status": "该对只有一边"}
            continue
        full = [roc_auc_score(y, p[m]) for _, p, _ in preds]
        uniq = np.unique(g)
        idx_by = {gg: np.where(g == gg)[0] for gg in uniq}
        rng = np.random.RandomState(0)
        reps = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[gg] for gg in pick])
            if len(np.unique(y[idx])) < 2:
                continue
            reps.append(float(np.mean([roc_auc_score(y[idx], p[m][idx]) for _, p, _ in preds])))
        reps = np.array(reps)
        lo, hi = (float(x) for x in np.percentile(reps, [2.5, 97.5]))
        se = (hi - lo) / (2 * 1.959964)
        t49[name] = {"n": int(m.sum()), "n_paper_clusters": int(len(uniq)), "n_seed": len(preds),
                     "positive_class": pos_name,
                     "auroc_mean_over_seeds": round(float(np.mean(full)), 6),
                     "ci95": [round(lo, 6), round(hi, 6)],
                     "se": round(se, 6), "mde_80pct": round(Z * se, 6),
                     "note": "MDE = (1.96+0.84)×SE；区间由按论文 cluster bootstrap 1,000 次得到，"
                             "每个 replicate 内逐 seed 重算再平均（含种子方差）；"
                             "小于 MDE 的差异无法与噪声区分，不得写成\"更好\""}
        print("  [MDE] %-18s n=%-5d 正类=%-18s AUROC %.4f [%.4f, %.4f] SE %.4f MDE %.4f"
              % (name, m.sum(), pos_name, t49[name]["auroc_mean_over_seeds"], lo, hi, se, t49[name]["mde_80pct"]))
    out["T4_9"] = {"pairs": t49, "alpha": 0.05, "power": 0.8, "n_boot": args.n_boot,
                   "note": "分型对的 MDE；正类按来源显式写死；区间含种子方差；跨 0 的结论不得写成更好"}

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
