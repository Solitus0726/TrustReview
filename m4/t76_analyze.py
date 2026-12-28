# T7.6 分析：论文表 3 另两块消融（文本表示、注意力聚合）与 M0|3t 基准的同 seed 配对比较。
# 口径与关系消融一致：三类图 + 残差底座，同 seed 配对；区间按**论文**聚类 bootstrap 1000 次，
# 每个 replicate 内部逐 seed 重算再平均（含种子方差）。判读用 ±0.01 等效界。
#
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python t76_analyze.py --map ~/trustreview/out/t76_launch_map.tsv --out ~/trustreview/out/t76_result.json

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CSV = "data/rebu_reviews/dataset0416_rebuttal.csv"
SAVES = "saves/MECCH/all_3type_paper"
BASE_ARMS = ["M0|3t"]          # 基准：三类图 + 残差、无注入特征
BOUND = 0.01


def auroc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="发车表 tag/gpu/seed/dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default=os.path.expanduser("~/trustreview/out/t74_runs.tsv"),
                    help="index_runs.py 产出的 run 总表（用来认基准 run）")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--boot_seed", type=int, default=20260924)
    a = ap.parse_args()

    df = pd.read_csv(CSV)
    paper = df["Paper_id"].values

    # --- 基准 run：一律比 run_args 的全部旋钮，不靠 arm 标签
    # 坑：索引的 arm 只由注入列推导，注意力变体（--context_encoder attention）也会被标成 M0|3t，
    # 跑完后会冒充基准、与真正的基准同 seed 撞车。所以必须读 run_args.json 逐项核对。
    def is_clean_base(dirnum):
        p = os.path.join(SAVES, str(dirnum), "run_args.json")
        if not os.path.exists(p):
            return False
        with open(p, encoding="utf-8") as fh:
            ra = json.load(fh)
        return (ra.get("context_encoder") == "mean" and ra.get("no_text") is False
                and ra.get("no_ewrite") is False and ra.get("no_eabout") is False
                and ra.get("no_ereview") is False and ra.get("residual") is True
                and ra.get("n_epochs") == 500 and ra.get("patience") == 50
                and ra.get("edge_feature") in ("none", None))

    idx = pd.read_csv(a.index, sep="\t")
    cand = idx[(idx["dataset"] == "all_3type_paper") & (idx["arm"].isin(BASE_ARMS))
               & (idx["status"] == "done")]
    cand = cand[[is_clean_base(r) for r in cand["run"]]]
    dup = cand["seed"][cand["seed"].duplicated()].tolist()
    assert not dup, "基准里同 seed 有多个 run，需要人工确认：%s" % dup
    base_dir = {int(r["seed"]): str(r["run"]) for _, r in cand.iterrows()}
    print("基准 M0|3t（已按 run_args 过滤）可用 seed→dir：", base_dir)

    # --- 新跑的 run
    mp = pd.read_csv(a.map, sep="\t")
    blocks = {}
    for _, r in mp.iterrows():
        blocks.setdefault(r["tag"], {})[int(r["seed"])] = str(r["dir"])
    print("新跑：", {k: v for k, v in blocks.items()})

    def load(dirnum):
        z = np.load(os.path.join(SAVES, str(dirnum), "test_predictions.npz"))
        return z["node_id"], z["prob"][:, 1], z["label"]

    out = {"dataset": "all_3type_paper", "equivalence_bound": BOUND,
           "base_arm": BASE_ARMS[0], "base_dir": base_dir, "blocks": {}}

    for tag, seeds in blocks.items():
        common = sorted(set(seeds) & set(base_dir))
        if not common:
            print("!! %s 与基准没有共同 seed" % tag)
            continue
        # 还没跑完的块直接跳过（缺 test_predictions.npz），不阻断其他块
        missing = [s for s in common
                   if not os.path.exists(os.path.join(SAVES, str(seeds[s]), "test_predictions.npz"))
                   or not os.path.exists(os.path.join(SAVES, str(base_dir[s]), "test_predictions.npz"))]
        if missing:
            print("-- %s 还没跑完（缺预测的 seed：%s），本轮跳过" % (tag, missing))
            out.setdefault("pending_blocks", {})[tag] = {"missing_seeds": missing,
                                                         "seeds_in_map": sorted(seeds)}
            continue
        per_seed, probs = [], {}
        nid0 = None
        for s in common:
            nb, pb, lb = load(base_dir[s])
            nv, pv, lv = load(seeds[s])
            assert np.array_equal(nb, nv) and np.array_equal(lb, lv), "测试节点不一致"
            assert int((df["label"].values[nb] != lb).sum()) == 0, "标签与 CSV 不符"
            if nid0 is None:
                nid0 = nb
            ab, av = auroc(lb, pb), auroc(lv, pv)
            per_seed.append({"seed": s, "base_dir": base_dir[s], "var_dir": seeds[s],
                             "auroc_base": ab, "auroc_var": av, "delta": av - ab})
            probs[s] = (pb, pv)
        d = np.array([x["delta"] for x in per_seed])
        y = df["label"].values[nid0]
        pap = paper[nid0]

        # 论文聚类 bootstrap：每个 replicate 内逐 seed 重算 AUROC 再平均
        rng = np.random.default_rng(a.boot_seed)
        papers = np.unique(pap)
        rows_by_paper = {p: np.where(pap == p)[0] for p in papers}
        diffs = []
        for _ in range(a.n_boot):
            pick = rng.choice(papers, size=len(papers), replace=True)
            rows = np.concatenate([rows_by_paper[p] for p in pick])
            yy = y[rows]
            if len(np.unique(yy)) < 2:
                continue
            ds = [auroc(yy, probs[s][1][rows]) - auroc(yy, probs[s][0][rows]) for s in common]
            diffs.append(float(np.mean(ds)))
        lo, hi = (np.percentile(diffs, [2.5, 97.5]) if diffs else (None, None))
        if lo is None:
            verdict = "样本不足"
        elif lo > BOUND:
            verdict = "优越"
        elif hi < -BOUND:
            verdict = "劣于基准"
        elif lo >= -BOUND and hi <= BOUND:
            verdict = "等价"
        else:
            verdict = "不确定"
        out["blocks"][tag] = {
            "seeds": common, "per_seed": per_seed,
            "delta_mean": float(d.mean()), "delta_sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            "ci95_by_paper": [float(lo), float(hi)], "n_boot_used": len(diffs),
            "n_papers": int(len(papers)), "verdict_vs_equiv": verdict,
            "acc_mean": None,
        }
        print("%-14s seeds=%s ΔAUROC=%+.4f [%+.4f, %+.4f] %s"
              % (tag, common, d.mean(), lo, hi, verdict))

    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
