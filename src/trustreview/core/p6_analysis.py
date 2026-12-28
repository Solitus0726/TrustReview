# P6 汇总：读 `saves/MECCH/p6_*` 的 run 与 test_predictions.npz，产出 T6.1/T6.2/T6.4/T6.5 四张表。
# 口径：
#   * AUROC 一律用**测试侧逐节点概率**；跨 seed 给均值 ± 标准差；
#   * 与主口径的对比按"每臂逐 seed 配对"再做区间（T6.1/T6.2/T6.4）；
#   * T6.5 是 OOF：把 5 折的折外预测拼起来，得到全部 796 篇配对论文的 LLM 行预测，再做论文内配对分析；
#   * 判读沿用三值口径（优越/等价/不确定），等效界 ±0.01。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python p6_analysis.py --out ~/trustreview/results/p6_analysis.json

import argparse
import glob
import json
import os
from collections import defaultdict
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EQUIV = 0.01
ARMS = {"M0": ("none", ""), "M1": ("feat_all.npz", "z"), "M4": ("feat_all.npz", "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3")}


def arm_of(a):
    ef = os.path.basename(str(a.get("edge_feature") or "none"))
    cols = (a.get("edge_feature_cols") or "").strip()
    for k, (f, c) in ARMS.items():
        if ef == f and cols == c:
            return k
    return None


def collect(prefix):
    # 扫描 saves/MECCH/<prefix>* 下所有完成的 run：(dataset, arm, seed) -> (dir, auroc, pred)
    out = defaultdict(dict)
    for d in sorted(glob.glob("saves/MECCH/%s*/[0-9]*" % prefix)):
        ds = os.path.basename(os.path.dirname(d))
        ra, rp, tp = (os.path.join(d, x) for x in ("run_args.json", "result.txt", "test_predictions.npz"))
        if not (os.path.exists(ra) and os.path.exists(rp) and os.path.exists(tp)):
            continue
        try:
            a = json.load(open(ra, encoding="utf-8"))
        except Exception:
            continue
        if int(a.get("n_epochs", 0) or 0) < 10:
            continue
        arm = arm_of(a)
        if arm is None:
            continue
        z = np.load(tp, allow_pickle=False)
        p = z["prob"].astype(np.float64)
        p = p[:, 1] if p.ndim == 2 else p
        out[ds][(arm, int(a.get("seed", -1)))] = {
            "dir": d, "auroc": float(roc_auc_score(z["label"].ravel().astype(int), p)),
            "node_id": z["node_id"].astype(np.int64), "prob": p,
            "label": z["label"].ravel().astype(np.int64)}
    return out


def ms(vals):
    v = np.array(vals, float)
    return {"n": int(v.size), "mean": round(float(v.mean()), 6),
            "sd": round(float(v.std(ddof=1)), 6) if v.size > 1 else None,
            "min": round(float(v.min()), 6), "max": round(float(v.max()), 6),
            "range": round(float(v.max() - v.min()), 6), "per_seed": [round(float(x), 6) for x in v]}


def pair_delta(ds, A, B, pap_test, n_boot=1000):
    # 同一数据集里两臂的逐 seed 配对差；区间按**论文** cluster bootstrap（replicate 内逐 seed 重算再平均）
    seeds = sorted(set(s for (a, s) in ds if a == A) & set(s for (a, s) in ds if a == B))
    if not seeds:
        return None
    y = ds[(A, seeds[0])]["label"]
    nid = ds[(A, seeds[0])]["node_id"]
    for s in seeds:
        assert np.array_equal(ds[(A, s)]["node_id"], nid), "各 seed 测试节点不一致"
    pa = [ds[(A, s)]["prob"] for s in seeds]
    pb = [ds[(B, s)]["prob"] for s in seeds]
    d = [float(roc_auc_score(y, pb[i]) - roc_auc_score(y, pa[i])) for i in range(len(seeds))]
    uniq = np.unique(pap_test)
    grp = {p: np.where(pap_test == p)[0] for p in uniq}
    rng = np.random.RandomState(0)
    reps, skipped, err = [], 0, None
    for _ in range(n_boot):
        pick = rng.randint(0, len(uniq), len(uniq))
        idx = np.concatenate([grp[uniq[j]] for j in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            skipped += 1
            continue
        try:
            reps.append(float(np.mean([roc_auc_score(yy, pb[i][idx]) - roc_auc_score(yy, pa[i][idx])
                                       for i in range(len(seeds))])))
        except Exception as exc:      # 不让 bootstrap 静默变空
            err = "%s: %s" % (type(exc).__name__, exc)
            break
    reps = np.array(reps)
    n_pos = int(sum(1 for x in d if x > 0))
    need = {10: 8, 5: 4, 3: 2}.get(len(seeds), max(2, int(np.ceil(0.8 * len(seeds)))))
    lo, hi = (float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))) if reps.size else (None, None)
    if lo is None:
        verdict = "样本不足"
    elif lo > EQUIV:
        verdict = "优越"
    elif lo >= -EQUIV and hi <= EQUIV:
        verdict = "等价"
    elif hi < -EQUIV:
        verdict = "更差"
    else:
        verdict = "不确定"
    if verdict in ("优越", "更差") and max(n_pos, len(seeds) - n_pos) < need:
        verdict = "不确定（seed 方向数不足）"
    return {"n_seed": len(seeds), "delta_mean": round(float(np.mean(d)), 6),
            "delta_per_seed": [round(x, 6) for x in d], "n_seed_positive": n_pos,
            "seed_rule_required": need, "ci95_by_paper": [round(lo, 6) if lo is not None else None,
                                                          round(hi, 6) if hi is not None else None],
            "n_boot_used": int(reps.size), "n_boot_skipped_single_class": skipped,
            "bootstrap_error": err,
            "n_test_rows": int(len(y)), "n_test_papers": int(len(uniq)),
            "test_label_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
            "verdict": verdict}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--main_probs", default=os.path.expanduser("~/trustreview/results/p2_probs"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    pap = df.Paper_id.to_numpy()
    src = df["source"].astype(str).to_numpy()
    lab = df["label"].astype(int).to_numpy()

    R = {"created_at": datetime.now().isoformat(timespec="seconds"),
         "equivalence_bound": EQUIV,
         "note": "零重训之外的部分（T6.1/T6.2/T6.4/T6.5）都由本脚本从 run 的 test_predictions.npz 汇总"}

    # ---------- T6.1 / T6.2 / T6.4 ----------
    for key, prefix, title in (("T6_1_kfold", "p6_t61_fold", "分组 5 折"),
                               ("T6_2_source", "p6_t62_source", "来源分组划分"),
                               ("T6_4_row", "p6_t64_row", "行级划分")):
        data = collect(prefix)
        if not data:
            R[key] = {"status": "尚无 run（跑批未完）"}
            continue
        rec = {"title": title, "datasets": {}}
        for ds in sorted(data):
            arms = defaultdict(list)
            for (arm, seed), v in data[ds].items():
                arms[arm].append(v["auroc"])
            rec["datasets"][ds] = {a: ms(v) for a, v in sorted(arms.items())}
            # 测试侧论文数组：node_id 即评审节点下标，而**节点下标 == CSV 行号**
            # （build_merged_graph 按 CSV 行序加评审节点；已在 fold 图与主图上逐一验过 row_id == arange）。
            # 这里**故意不读图**——驱动跑完一个配置就把那张图删掉，读图会让汇总在跑批中途失败。
            anyv = next(iter(data[ds].values()))
            pap_test = pap[anyv["node_id"]]
            if "M0" in arms and "M4" in arms:
                rec["datasets"][ds]["delta_M4_minus_M0"] = pair_delta(data[ds], "M0", "M4", pap_test)
            if "M0" in arms and "M1" in arms:
                rec["datasets"][ds]["delta_M1_minus_M0"] = pair_delta(data[ds], "M0", "M1", pap_test)
        # 五折的折间区间
        if key == "T6_1_kfold" and len(rec["datasets"]) > 1:
            for arm in ("M0", "M4", "M1"):
                per = [rec["datasets"][d][arm]["mean"] for d in sorted(rec["datasets"]) if arm in rec["datasets"][d]]
                if len(per) > 1:
                    rec.setdefault("across_folds", {})[arm] = ms(per)
        R[key] = rec

    # ---------- T6.5：配对 OOF ----------
    t65 = {"title": "配对 OOF（796 篇配对论文）", "versions": {}}
    paired = defaultdict(lambda: {"r": 0, "f": 0})
    for i in range(len(df)):
        if src[i] == "LLM":
            paired[pap[i]]["f" if lab[i] == 1 else "r"] += 1
    is_paired = np.array([p in paired and paired[p]["r"] > 0 and paired[p]["f"] > 0 for p in pap])
    for ver in (1, 2):
        data = collect("p6_t65_v%d_fold" % ver)
        if not data:
            t65["versions"]["v%d" % ver] = {"status": "尚无 run"}
            continue
        acc = {}
        for ds in sorted(data):
            for (arm, seed), v in data[ds].items():
                acc.setdefault(arm, []).append((ds, v))
        vrec = {"n_folds": len(data), "folds": sorted(data)}
        for arm, lst in sorted(acc.items()):
            # 折外预测拼接：node_id 即评审节点下标，而节点下标 == CSV 行号（同上的不变量，不读图）
            rows, probs, labs = [], [], []
            for ds, v in lst:
                rows.append(v["node_id"])
                probs.append(v["prob"])
                labs.append(v["label"])
            row = np.concatenate(rows)
            pr = np.concatenate(probs)
            lb = np.concatenate(labs)
            assert len(np.unique(row)) == len(row), "折外预测有重复行，OOF 拼装出错"
            m = is_paired[row]                      # 配对论文的**全部行**（含真评审/拼接假/LLM）
            is_llm_row = src[row] == "LLM"          # 真正的 LLM 行——方案 §5.7 的配对设计针对的是这一批
            mm = m & is_llm_row
            rec = {"n_paired_paper_rows": int(m.sum()), "n_papers": int(len(np.unique(pap[row][m]))),
                   # 口径更正：早先把这一项误命名为 auroc_llm_rows，它其实是"配对论文全部行"的 AUC
                   "auroc_paired_paper_all_rows": round(float(roc_auc_score(lb[m], pr[m])), 6),
                   "n_llm_rows": int(mm.sum()),
                   "auroc_llm_rows_only": round(float(roc_auc_score(lb[mm], pr[mm])), 6) if mm.sum() > 1 else None,
                   "n_llm_r": int((lb[mm] == 0).sum()), "n_llm_f": int((lb[mm] == 1).sum())}
            # 论文内配对：同篇内 **LLM-R vs LLM-F** 的 AUC（只用 LLM 行），再跨论文平均
            within = []
            for p in np.unique(pap[row][mm]):
                mmm = mm & (pap[row] == p)
                yy = lb[mmm]
                if len(np.unique(yy)) == 2:
                    within.append(float(roc_auc_score(yy, pr[mmm])))
            rec["within_paper_llm_auroc_mean"] = round(float(np.mean(within)), 6) if within else None
            rec["n_within_paper_obs"] = len(within)
            vrec[arm] = rec
        t65["versions"]["v%d" % ver] = vrec
    # 两版差额 = 信息损失
    if all("M4" in t65["versions"].get("v%d" % v, {}) for v in (1, 2)):
        a = t65["versions"]["v1"]["M4"]["auroc_paired_paper_all_rows"]
        b = t65["versions"]["v2"]["M4"]["auroc_paired_paper_all_rows"]
        t65["information_loss_v1_minus_v2_M4"] = round(a - b, 6)
        t65["note"] = ("v1 = 主口径训练集 + 其余配对论文；v2 = 只在配对论文上训练。"
                       "v1 − v2 的差额就是'把主口径训练集也算进去'带来的信息增益，反过来看就是"
                       "只在配对论文上训练的信息损失。两版的 test/val 完全相同。")
    R["T6_5_paired_oof"] = t65

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("=== 汇总 ===")
    for key in ("T6_1_kfold", "T6_2_source", "T6_4_row"):
        v = R.get(key, {})
        if "datasets" not in v:
            print("[%s] %s" % (key, v.get("status")))
            continue
        print("[%s] %s" % (key, v["title"]))
        for ds, d in v["datasets"].items():
            s = " ".join("%s %.4f" % (a, d[a]["mean"]) for a in ("M0", "M1", "M4") if a in d)
            print("   %-24s %s" % (ds, s))
        if "across_folds" in v:
            for a, m in v["across_folds"].items():
                print("   折间 %s：均值 %.4f 极差 %.4f [%.4f, %.4f]"
                      % (a, m["mean"], m["range"], m["min"], m["max"]))
    v = R.get("T6_5_paired_oof", {})
    for ver, d in (v.get("versions") or {}).items():
        if "M4" in d:
            print("[T6.5 %s] 折外 %d 行 / %d 篇 / 其中 LLM 行 %d | M4 全部行 AUC %.4f | LLM 行 AUC %s | 论文内 LLM 配对 AUC %s"
                  % (ver, d["M4"]["n_paired_paper_rows"], d["M4"]["n_papers"], d["M4"]["n_llm_rows"],
                     d["M4"]["auroc_paired_paper_all_rows"], d["M4"]["auroc_llm_rows_only"],
                     d["M4"]["within_paper_llm_auroc_mean"]))
    if "information_loss_v1_minus_v2_M4" in v:
        print("   v1 − v2（M4）= %+.4f（信息损失）" % v["information_loss_v1_minus_v2_M4"])
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
