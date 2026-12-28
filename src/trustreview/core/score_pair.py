# 任意两个"打分器"的配对比较：一边是多次重复的 run（如 M4 的 10 个 seed），
# 一边是**确定性**的规则式对照（如廉价事实核查的逐行分数）。
# 口径与 T2.3 / arm_pair.py 一致：只在测试侧同一批行上比；每个 replicate 内**逐 seed 重算 AUROC 再平均**
# （把种子方差算进区间）；按论文 cluster bootstrap 1,000 次；判读按等效界 ±0.01 与 seed 规则。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python score_pair.py --alt_npz ~/trustreview/results/t53_factcheck_scores.npz --alt_key score_ta \
#       --alt_name 廉价事实核查 --base_name M4 --subset all --out ~/trustreview/results/t23_ninth.json

import argparse
import glob
import json
import os
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EQUIV = 0.01
SUBSETS = {"all": None, "orig_concat": ("original_review", "concatenate"),
           "orig_llmf": ("original_review", "LLM"), "llm": ("LLM", "LLM")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--val_probs", default=os.path.expanduser("~/trustreview/results/p2_probs"))
    ap.add_argument("--base_arm", default="M4", help="多次重复那一侧的臂名（p2_probs 里的前缀）")
    ap.add_argument("--base_name", default="M4")
    ap.add_argument("--alt_npz", required=True, help="对照的逐行分数 npz（需含 row_id 与分数列）")
    ap.add_argument("--alt_key", required=True)
    ap.add_argument("--alt_name", default="对照")
    ap.add_argument("--subset", default="all", choices=sorted(SUBSETS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    pap = df.Paper_id.to_numpy()
    src = df["source"].astype(str).to_numpy()
    lab = df["label"].astype(int).to_numpy()

    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    row_id = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    mte = g.nodes["review"].data["test_mask"].numpy().astype(bool)
    assert np.array_equal(row_id, np.arange(len(row_id))), "评审节点下标 != CSV 行号"

    z = np.load(args.alt_npz, allow_pickle=False)
    rid, alt = z["row_id"].astype(np.int64), z[args.alt_key].astype(np.float64)
    pos = {int(r): i for i, r in enumerate(rid)}
    alt_full = np.array([alt[pos[i]] for i in range(len(row_id))])

    bases = {}
    for f in sorted(glob.glob(os.path.join(args.val_probs, "%s_s*.npz" % args.base_arm))):
        seed = int(os.path.basename(f).split("_s")[1].split(".")[0])
        zz = np.load(f, allow_pickle=False)
        p = zz["prob"].astype(np.float64)
        bases[seed] = p[:, 1] if p.ndim == 2 else p
    seeds = sorted(bases)
    if not seeds:
        raise SystemExit("没找到 %s 的逐节点概率" % args.base_arm)

    # 子集掩码（只取测试侧）
    if args.subset == "all":
        m = mte.copy()
    elif args.subset == "llm":
        m = mte & (src == "LLM")
    else:
        a, b = SUBSETS[args.subset]
        m = mte & ((src == a) | (src == b))
    y = lab[m]
    assert len(np.unique(y)) == 2, "子集 %s 在测试侧只有一类" % args.subset
    pap_m = pap[m]
    papers = np.unique(pap_m)
    grp = {p: np.where(pap_m == p)[0] for p in papers}

    base_au = {s: float(roc_auc_score(y, bases[s][m])) for s in seeds}
    alt_au = float(roc_auc_score(y, alt_full[m]))
    d_seed = [base_au[s] - alt_au for s in seeds]
    rng = np.random.RandomState(0)
    reps = []
    for _ in range(args.n_boot):
        pick = rng.randint(0, len(papers), len(papers))
        idx = np.concatenate([grp[papers[j]] for j in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        reps.append(float(np.mean([roc_auc_score(yy, bases[s][m][idx]) for s in seeds]) - roc_auc_score(yy, alt_full[m][idx])))
    lo, hi = float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
    n_pos = int(sum(1 for x in d_seed if x > 0))
    need = {10: 8, 5: 4, 3: 2}.get(len(seeds), max(2, int(np.ceil(0.8 * len(seeds)))))
    seed_ok = max(n_pos, len(seeds) - n_pos) >= need
    if lo > EQUIV:
        verdict = "优越"
    elif lo >= -EQUIV and hi <= EQUIV:
        verdict = "等价"
    elif hi < -EQUIV:
        verdict = "更差（负向超出等效界）"
    else:
        verdict = "不确定"
    if not seed_ok and verdict in ("优越", "更差（负向超出等效界）"):
        verdict = "不确定（区间够但 seed 方向数不足）"

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "subset": args.subset, "n_rows": int(m.sum()), "n_papers": int(len(papers)),
           "base": {"name": args.base_name, "arm": args.base_arm, "n_seed": len(seeds), "seeds": seeds,
                    "auroc_per_seed": {str(s): round(base_au[s], 6) for s in seeds},
                    "auroc_mean": round(float(np.mean(list(base_au.values()))), 6)},
           "alt": {"name": args.alt_name, "npz": args.alt_npz, "key": args.alt_key,
                   "auroc": round(alt_au, 6)},
           "delta_mean": round(float(np.mean(d_seed)), 6),
           "delta_per_seed": [round(x, 6) for x in d_seed],
           "delta_ci95_by_paper": [round(lo, 6), round(hi, 6)],
           "n_seed_delta_positive": n_pos, "seed_rule_required": need, "seed_rule_met": bool(seed_ok),
           "n_boot_used": len(reps), "equivalence_bound": EQUIV, "verdict": verdict,
           "note": "Δ = %s − %s；每个 replicate 内逐 seed 重算 AUROC 再平均；按论文 cluster bootstrap"
                   % (args.base_name, args.alt_name)}
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("[%s] %s %.4f vs %s %.4f  Δ=%+.4f [%+.4f, %+.4f]  seed 同向 %d/%d（需 ≥%d） → %s"
          % (args.subset, args.base_name, out["base"]["auroc_mean"], args.alt_name, alt_au,
             out["delta_mean"], lo, hi, max(n_pos, len(seeds) - n_pos), len(seeds), need, verdict))
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
