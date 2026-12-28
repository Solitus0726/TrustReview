# T7.5 分析：去模板词后，检测器在"指纹行"上还剩多少。
#
# 口径（冻结协议，不重训）：
#   * 阈值 = 各 seed 早在 T4.4 就在**验证集**上选定的那个阈值（t44_t45.json 的 val_thr_per_seed），
#     两臂共用同一个阈值——部署时阈值不会因语料变化而改。
#   * 指纹行 = 原始评审文本里含 11 个指纹词的测试行（由 t75_neutralize.py 的同一条规则确定）。
#   * 原始臂的逐节点概率直接取 run 目录的 test_predictions.npz；neut 臂取 t44_score.py 的输出。
#   * 区间按**论文**聚类 bootstrap 1,000 次；判读用三值口径与 ±0.01 等效界。
#
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python t75_analyze.py --out ~/trustreview/out/t75_result.json

import argparse
import collections
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CSV = "data/rebu_reviews/dataset0416_rebuttal.csv"
SAVES = "saves/MECCH/all_2type_paper"
M4 = ["15", "16", "17", "18", "19", "20", "21", "22", "24", "27"]
M0 = ["2", "4", "6", "9", "8", "10", "11", "12", "13", "14"]
TOK = re.compile(r"\b[A-Z][A-Za-z]*[A-Z][A-Za-z]*\b")
BOUND = 0.01


def fp_tokens(df, min_df=30):
    is_fake = ((df["source"] == "LLM") & (df["label"] == 1)).values
    df_fake, df_other = collections.Counter(), collections.Counter()
    for i, t in enumerate(df["review"].fillna("").astype(str)):
        tgt = df_fake if is_fake[i] else df_other
        for tok in set(TOK.findall(t)):
            tgt[tok] += 1
    return sorted([t for t, c in df_fake.items() if c >= min_df and df_other[t] == 0],
                  key=lambda t: -df_fake[t])


def auroc(y, s):
    y = np.asarray(y)
    return None if len(np.unique(y)) < 2 else float(roc_auc_score(y, s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--saves", default=SAVES)
    ap.add_argument("--neut_dir", default=os.path.expanduser("~/trustreview/out/t75_probs"))
    ap.add_argument("--t44", default=os.path.expanduser("~/trustreview/out/t44_t45.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--boot_seed", type=int, default=20260923)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    fps = fp_tokens(df)
    has_fp = np.array([any(t in set(TOK.findall(x)) for t in fps)
                       for x in df["review"].fillna("").astype(str)])
    paper = df["Paper_id"].values
    y_all = df["label"].values
    print("指纹词 %d 个，命中 %d 行" % (len(fps), int(has_fp.sum())))

    thr = {}
    if os.path.exists(a.t44):
        with open(a.t44, encoding="utf-8") as fh:
            cells = json.load(fh)["cells"]
        for k in cells:
            if "allfake_paper" in k and "val_thr_per_seed" in cells[k]:
                for s, t in cells[k]["val_thr_per_seed"].items():
                    thr[int(s)] = float(t)
                break
    print("冻结阈值（来自 T4.4 验证集选择，键=seed）：", thr)

    # run 目录 → seed 一律从各 run 自己的 run_args.json 读（不靠目录号猜）
    seed_of = {}
    for d in M4:
        ra = os.path.join(a.saves, d, "run_args.json")
        with open(ra, encoding="utf-8") as fh:
            seed_of[d] = int(json.load(fh)["seed"])
    print("run→seed：", seed_of)

    # ---- 读两臂的逐节点概率
    # 原始臂：run 目录的 test_predictions.npz（node_id + prob[:,1]=判假概率）
    # neut 臂：t44_score.py 输出（全库一维 prob + row_id + 三侧掩码），按 row_id 对齐
    orig, neut, test_ids = {}, {}, None
    val_prob_neut, val_id_neut = None, None
    for d in M4:
        z = np.load(os.path.join(a.saves, d, "test_predictions.npz"))
        orig[d] = (z["node_id"], z["prob"][:, 1], z["label"])
        assert int((y_all[z["node_id"]] != z["label"]).sum()) == 0, "标签与 CSV 不符（%s）" % d
        if test_ids is None:
            test_ids = z["node_id"]
        else:
            assert np.array_equal(test_ids, z["node_id"]), "测试节点集合不一致"
        p = os.path.join(a.neut_dir, "neut__%s.npz" % d)
        if not os.path.exists(p):
            print("!! 缺", p)
            continue
        nz = np.load(p)
        pr_all, rid = nz["prob"], nz["row_id"]
        assert len(rid) == len(df), "neut 臂行数与 CSV 不符"
        pos = {int(v): i for i, v in enumerate(rid)}
        idx = np.array([pos[int(v)] for v in test_ids])
        neut[d] = pr_all[idx]
        if val_prob_neut is None:
            mv = nz["mask_val"]
            val_prob_neut, val_id_neut = pr_all[mv], rid[mv]
            # 方向自检：一维 prob 应当是判假概率
            au = auroc(y_all[rid], pr_all)
            print("neut 臂全库 AUC（正类=假）= %.4f（>0.5 说明 prob 是判假概率）" % au)
            res_dir = au
    print("neut 臂可用 run 数 %d" % len(neut))

    sub = has_fp[test_ids]
    y = y_all[test_ids]
    pap = paper[test_ids]
    n_fp = int(sub.sum())
    print("测试集 %d 行，其中指纹行 %d 行，指纹行真假分布 %s"
          % (len(test_ids), n_fp, dict(collections.Counter(y[sub]))))

    seeds = [int(d) for d in M4 if d in neut]
    res = {"n_fingerprint_tokens": len(fps), "fingerprint_tokens": fps,
           "n_test_rows": int(len(test_ids)), "n_fingerprint_rows": n_fp,
           "thresholds": thr, "seeds": seeds, "per_seed": [], "equivalence_bound": BOUND}

    order = np.argsort(test_ids)
    for d in [x for x in M4 if x in neut]:
        s = seed_of[d]
        t = thr.get(s)
        nid, po, lab = orig[d]
        pn = neut[d]
        rec = {"run": d, "seed": s, "val_thr": t}
        if t is not None:
            rec["det_orig_fp"] = float((po[sub] >= t).mean())
            rec["det_neut_fp"] = float((pn[sub] >= t).mean())
            rec["det_delta_fp"] = rec["det_neut_fp"] - rec["det_orig_fp"]
            m = ~sub
            rec["fpr_orig_rest"] = float((po[m & (lab == 0)] >= t).mean())
            rec["fpr_neut_rest"] = float((pn[m & (lab == 0)] >= t).mean())
        # AUROC：指纹行（全假）对全部测试真行
        m = sub | (lab == 0)
        rec["auroc_fp_orig"] = auroc(lab[m], po[m])
        rec["auroc_fp_neut"] = auroc(lab[m], pn[m])
        rec["auroc_fp_delta"] = (rec["auroc_fp_neut"] - rec["auroc_fp_orig"]
                                 if rec["auroc_fp_neut"] and rec["auroc_fp_orig"] else None)
        rec["auroc_all_orig"] = auroc(lab, po)
        rec["auroc_all_neut"] = auroc(lab, pn)
        rec["auroc_all_delta"] = rec["auroc_all_neut"] - rec["auroc_all_orig"]
        res["per_seed"].append(rec)

    def agg(key):
        v = [r[key] for r in res["per_seed"] if r.get(key) is not None]
        return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                "n": len(v)}

    res["summary"] = {k: agg(k) for k in
                      ["det_orig_fp", "det_neut_fp", "det_delta_fp",
                       "auroc_fp_orig", "auroc_fp_neut", "auroc_fp_delta",
                       "auroc_all_orig", "auroc_all_neut", "auroc_all_delta"]}

    # 指纹行上的配对区间（按论文聚类 bootstrap；逐 seed 重算均值再取区间）
    if n_fp > 0:
        rng = np.random.default_rng(a.boot_seed)
        pap_sub = pap[sub]                      # 只用指纹行的论文做聚类
        papers = np.unique(pap_sub)
        idx_by_paper = {p: np.where(pap_sub == p)[0] for p in papers}
        used = [x for x in M4 if x in neut]
        d_orig = np.array([(orig[d][1][sub] >= thr.get(seed_of[d], 0.5)) for d in used], dtype=float)
        d_neut = np.array([(neut[d][sub] >= thr.get(seed_of[d], 0.5)) for d in used], dtype=float)
        diffs = []
        for _ in range(a.n_boot):
            pick = rng.choice(papers, size=len(papers), replace=True)
            rows = np.concatenate([idx_by_paper[p] for p in pick])
            if len(rows) == 0:
                continue
            diffs.append(d_neut[:, rows].mean() - d_orig[:, rows].mean())
        if diffs:
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            res["det_delta_ci_by_paper"] = [float(lo), float(hi)]
            res["n_boot_used"] = len(diffs)
            res["n_papers_in_subset"] = int(len(papers))
            res["n_negatives_in_subset_auroc"] = int((y[sub] == 0).sum())

    # 判读
    s = res["summary"]
    dd = s["det_delta_fp"]["mean"]
    ad = s["auroc_fp_delta"]["mean"]
    if ad > BOUND:
        verdict = "优越（去模板词后反而更好）"
    elif ad < -BOUND:
        verdict = "不确定（掉超过等效界）"
    else:
        verdict = "等价（去模板词后基本不变）"
    res["verdict_auroc_fp"] = verdict
    res["note"] = ("冻结协议：阈值两臂共用 T4.4 在验证集选定的值，模型不重训。"
                   "指纹行 AUC = 指纹行（全为假）对全部测试真行；"
                   "区间按论文聚类 bootstrap。")
    res["neut_direction_check_auroc_all"] = res_dir
    # 次口径：若在 neut 臂的验证集上重新选阈值，阈值会漂到哪、测试集差多少
    if val_prob_neut is not None and val_id_neut is not None:
        yv = y_all[val_id_neut]
        grid = np.arange(0.05, 0.951, 0.01)
        accs = [float(((val_prob_neut >= t) == (yv == 1)).mean()) for t in grid]
        res["neut_val_selected_thr"] = float(grid[int(np.argmax(accs))])
        res["neut_val_best_acc"] = float(np.max(accs))

    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("指纹行检出率：原始 %.4f → 去模板词 %.4f（Δ %+.4f，区间 %s）"
          % (s["det_orig_fp"]["mean"], s["det_neut_fp"]["mean"], dd,
             res.get("det_delta_ci_by_paper")))
    print("指纹行 AUC ：原始 %.4f → 去模板词 %.4f（Δ %+.4f）"
          % (s["auroc_fp_orig"]["mean"], s["auroc_fp_neut"]["mean"], ad))
    print("全测试 AUC ：原始 %.4f → 去模板词 %.4f（Δ %+.4f）"
          % (s["auroc_all_orig"]["mean"], s["auroc_all_neut"]["mean"],
             s["auroc_all_delta"]["mean"]))
    print("判读：", verdict)
    print("写出", a.out)


if __name__ == "__main__":
    main()
