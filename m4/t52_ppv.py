# T5.2 PPV 曲线与人工复核协议（方案 §5.6）：零成本后验计算，不重训、不重跑。
# 做法：拿主案 M4 的**测试侧逐节点概率**（p2_probs，10 seed），在阈值网格上算 TPR/FPR（逐 seed 再平均），
#   再按不同 prevalence（1%/5%/10%，另附语料先验 36%/53% 作对照）算 PPV = TPR·π / (TPR·π + FPR·(1−π))。
#   两个口径都报：整体、以及分型子集（原始真 vs 跨论文拼接 / LLM），因为两类假的难度差一个量级。
#   最后给出"哪些阈值下 PPV 达标"的分数带，作为高分段人工确认、低分段放行的依据。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python t52_ppv.py --out ~/trustreview/results/t52_ppv.json

import argparse
import json
import os
from datetime import datetime

import dgl
import numpy as np
import pandas as pd

PREVALENCES = [0.01, 0.05, 0.10]
SUBSETS = {"all": None, "orig_concat": ("original_review", "concatenate"), "llm": ("LLM", "LLM")}


def ppv(tpr, fpr, pi):
    den = tpr * pi + fpr * (1 - pi)
    return float(tpr * pi / den) if den > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--val_probs", default=os.path.expanduser("~/trustreview/results/p2_probs"))
    ap.add_argument("--arm", default="M4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_thr", type=int, default=41)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    src = df["source"].astype(str).to_numpy()
    lab = df["label"].astype(int).to_numpy()
    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    mte = g.nodes["review"].data["test_mask"].numpy().astype(bool)

    probs = []
    for s in range(10):
        f = os.path.join(args.val_probs, "%s_s%d.npz" % (args.arm, s))
        if os.path.exists(f):
            z = np.load(f, allow_pickle=False)
            p = z["prob"].astype(np.float64)
            probs.append(p[:, 1] if p.ndim == 2 else p)
    print("%s：%d 个 seed 的测试侧概率" % (args.arm, len(probs)))
    thr_grid = np.round(np.linspace(0.05, 0.99, args.n_thr), 4)

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "arm": args.arm, "n_seed": len(probs), "prevalences": PREVALENCES,
           "corpus_prior": {"n_rows": int(len(df)), "prevalence": round(float(lab.mean()), 6),
                            "fake_share_orig_concat": round(float((src[lab == 1] == "concatenate").mean()), 6)},
           "note": ("PPV = TPR·π / (TPR·π + FPR·(1−π))。TPR/FPR 在**测试侧**按阈值网格算，逐 seed 再平均。"
                    "语料先验（假率 53%）远高于真实场景，所以曲线必须按 1%/5%/10% 读，"
                    "不能直接引用测试集上的精确率。"),
           "curves": {}}

    for name, pair in SUBSETS.items():
        if name == "all":
            m = mte.copy()
        elif name == "llm":
            m = mte & (src == "LLM")
        else:
            a, b = pair
            m = mte & ((src == a) | (src == b))
        y = lab[m]
        P = np.stack([p[m] for p in probs])           # (seed, n)
        rows = []
        for t in thr_grid:
            tpr = float(np.mean([((P[i] >= t) & (y == 1)).sum() / max(1, (y == 1).sum()) for i in range(len(probs))]))
            fpr = float(np.mean([((P[i] >= t) & (y == 0)).sum() / max(1, (y == 0).sum()) for i in range(len(probs))]))
            rec = {"threshold": float(t), "tpr": round(tpr, 6), "fpr": round(fpr, 6)}
            for pi in PREVALENCES:
                rec["ppv_%.2f" % pi] = round(ppv(tpr, fpr, pi), 6) if ppv(tpr, fpr, pi) is not None else None
            # 该阈值下的告警量：每 1000 篇里预计要人工复核多少条
            for pi in PREVALENCES:
                rec["flags_per_1000_%.2f" % pi] = round(1000 * (tpr * pi + fpr * (1 - pi)), 3)
            rows.append(rec)
        out["curves"][name] = {"n": int(m.sum()), "n_fake": int((y == 1).sum()), "n_real": int((y == 0).sum()),
                               "positive_definition": {"all": "label=1", "orig_concat": "concatenate",
                                                       "llm": "LLM 且 label=1"}[name],
                               "points": rows}
        # 达标阈值：PPV ≥ 0.5 / 0.8 的最低阈值（阈值越高 PPV 越高，取满足条件里最小的那个）
        for pi in PREVALENCES:
            for target in (0.5, 0.8):
                ok = [r for r in rows if r["ppv_%.2f" % pi] is not None and r["ppv_%.2f" % pi] >= target]
                if ok:
                    best = min(ok, key=lambda r: r["threshold"])
                    out["curves"][name]["ppv_ge_%.1f_at_pi_%.2f" % (target, pi)] = {
                        "min_threshold": best["threshold"], "tpr": best["tpr"], "fpr": best["fpr"],
                        "ppv": best["ppv_%.2f" % pi], "recall_cost": round(1 - best["tpr"], 6),
                        "flags_per_1000": best["flags_per_1000_%.2f" % pi]}
                else:
                    out["curves"][name]["ppv_ge_%.1f_at_pi_%.2f" % (target, pi)] = None
        print("--- %s（n=%d，假 %d / 真 %d）---" % (name, m.sum(), (y == 1).sum(), (y == 0).sum()))
        for pi in PREVALENCES:
            for target in (0.5, 0.8):
                v = out["curves"][name]["ppv_ge_%.1f_at_pi_%.2f" % (target, pi)]
                print("   π=%.0f%%  PPV≥%.1f：%s" % (pi * 100, target,
                      ("阈值 ≥%.2f（TPR %.3f / FPR %.3f / 每千条复核 %.1f）" % (v["min_threshold"], v["tpr"], v["fpr"], v["flags_per_1000"]))
                      if v else "**在 0.05–0.99 全阈值范围内都达不到**"))

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
