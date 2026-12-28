# T6.3 剔除 small400 子集后的敏感度（零重训，方案 §5.7 第三条）。
# 动机：gap/halfsim 这一族特征最早是在 **400 篇小样本子集**上筛出来的。若那 400 篇与主表测试集重叠，
# 主表成绩就带"特征族筛选出处"的选择偏差。做法：拿主表同一批 run 的测试侧预测，**直接按论文子集重算**，
# 一个模型都不重训；给出剔除前后的 M0/M4 成绩、两臂差值、以及与主口径的差额。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python t63_subset.py --list ~/trustreview/results/small400-sample.txt --out ~/trustreview/results/t63_subset.json

import argparse
import json
import os
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EQUIV = 0.01


def boot_ci(y, pa, pb, papers, n_boot=1000, seed=0):
    # 按论文 cluster bootstrap，replicate 内重算 ΔAUROC（含种子维度由调用方先平均）
    uniq = np.unique(papers)
    grp = {p: np.where(papers == p)[0] for p in uniq}
    rng = np.random.RandomState(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.randint(0, len(uniq), len(uniq))
        idx = np.concatenate([grp[uniq[j]] for j in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        reps.append(float(np.mean([roc_auc_score(yy, b[idx]) - roc_auc_score(yy, a[idx])
                                   for a, b in zip(pa, pb)])))
    reps = np.array(reps)
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)), int(reps.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="small400 论文清单（每行一个 Paper_id）")
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--val_probs", default=os.path.expanduser("~/trustreview/results/p2_probs"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    small = {l.strip() for l in open(args.list, encoding="utf-8") if l.strip()}
    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    pap = df.Paper_id.to_numpy()
    lab = df["label"].astype(int).to_numpy()
    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    row_id = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    mte = g.nodes["review"].data["test_mask"].numpy().astype(bool)
    print("small400 清单 %d 篇；全库 %d 篇；清单命中全库 %d 篇"
          % (len(small), df.Paper_id.nunique(), len(small & set(pap))))

    probs = {}
    for arm in ("M0", "M4"):
        ps = []
        for s in range(10):
            f = os.path.join(args.val_probs, "%s_s%d.npz" % (arm, s))
            if os.path.exists(f):
                z = np.load(f, allow_pickle=False)
                p = z["prob"].astype(np.float64)
                ps.append(p[:, 1] if p.ndim == 2 else p)
        probs[arm] = ps
        print("  %s：%d 个 seed" % (arm, len(ps)))

    in_small_row = np.array([p in small for p in pap])
    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "list": os.path.abspath(args.list), "n_list_papers": len(small),
           "n_list_papers_in_corpus": len(small & set(pap)),
           "note": "零重训：同一批 run 的测试侧预测按论文子集直接重算。"
                   "small400 是 gap/halfsim 特征族最早的筛选子集，本项量的是'特征族筛选出处'的选择偏差。",
           "coverage": {}, "variants": {}}

    for name, mask in (("all_test", mte.copy()),
                       ("excl_small400", mte & ~in_small_row)):
        y = lab[mask]
        papm = pap[mask]
        n_paper = len(np.unique(papm))
        rec = {"n_rows": int(mask.sum()), "n_papers": int(n_paper),
               "n_fake": int((y == 1).sum()), "n_real": int((y == 0).sum()),
               "fake_rate": round(float(y.mean()), 6)}
        for arm in ("M0", "M4"):
            au = [float(roc_auc_score(y, p[mask])) for p in probs[arm]]
            rec[arm] = {"auroc_mean": round(float(np.mean(au)), 6),
                        "auroc_sd": round(float(np.std(au, ddof=1)), 6),
                        "per_seed": [round(x, 6) for x in au]}
        d = [rec["M4"]["per_seed"][i] - rec["M0"]["per_seed"][i] for i in range(len(probs["M0"]))]
        lo, hi, nb = boot_ci(y, [p[mask] for p in probs["M0"]], [p[mask] for p in probs["M4"]],
                             papm, args.n_boot)
        rec["delta_M4_minus_M0"] = {"mean": round(float(np.mean(d)), 6),
                                    "per_seed": [round(x, 6) for x in d],
                                    "ci95_by_paper": [round(lo, 6), round(hi, 6)], "n_boot_used": nb}
        out["variants"][name] = rec
        print("[%s] 行 %d / 论文 %d | M0 %.4f  M4 %.4f  Δ=%+.4f [%+.4f, %+.4f]"
              % (name, mask.sum(), n_paper, rec["M0"]["auroc_mean"], rec["M4"]["auroc_mean"],
                 rec["delta_M4_minus_M0"]["mean"], lo, hi))

    # 覆盖情况：small400 有多少落在测试侧、剔掉了多少测试行
    n_test_papers = len(np.unique(pap[mte]))
    hit_test = sorted(small & set(pap[mte]))
    out["coverage"] = {
        "n_test_papers": int(n_test_papers),
        "n_small400_in_test": len(hit_test),
        "share_of_test_papers_excluded": round(len(hit_test) / max(1, n_test_papers), 6),
        "test_rows_excluded": int((mte & in_small_row).sum()),
        "share_of_test_rows_excluded": round(float((mte & in_small_row).sum() / max(1, mte.sum())), 6),
        "small400_in_test_examples": hit_test[:10]}

    # 差额：剔除前后主口径成绩与两臂差值各变了多少
    a, b = out["variants"]["all_test"], out["variants"]["excl_small400"]
    out["difference"] = {
        "M0_auroc": round(b["M0"]["auroc_mean"] - a["M0"]["auroc_mean"], 6),
        "M4_auroc": round(b["M4"]["auroc_mean"] - a["M4"]["auroc_mean"], 6),
        "delta_M4_minus_M0": round(b["delta_M4_minus_M0"]["mean"] - a["delta_M4_minus_M0"]["mean"], 6),
        "note": "负值=剔除后变低，说明 small400 子集对主口径有正向贡献（选择偏差方向）"}
    print()
    print("测试侧论文 %d，其中 %d 篇属于 small400（占 %.1f%%），剔除 %d 行（%.1f%%）"
          % (n_test_papers, len(hit_test), 100.0 * len(hit_test) / max(1, n_test_papers),
             out["coverage"]["test_rows_excluded"], 100.0 * out["coverage"]["share_of_test_rows_excluded"]))
    print("剔除前后：M0 %+0.4f、M4 %+0.4f、两臂差 %+0.4f"
          % (out["difference"]["M0_auroc"], out["difference"]["M4_auroc"],
             out["difference"]["delta_M4_minus_M0"]))
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
