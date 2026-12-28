# 长度匹配的分型评估：在"原始真 vs 拼接假"这一对里，把每条假评审配一条词数最接近的真评审（不放回），
# 在匹配后的子集上重算 AUC，用来回答"内部一致性的增益是不是长度换个说法"。
# 同时报未匹配（全部该对行）的 AUC 作参照，并按论文分组对"新臂 对 W1f"做重采样区间。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python length_matched_eval.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt \
#       --arms "W1f=40,45,52" "C2=118,128,138" "ROB=151,152,153" --n_boot 2000

import argparse
import json
import os

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def paper_of_review(dataset):
    glist, _ = dgl.load_graphs("data/%s/graph.bin" % dataset)
    g = glist[0]
    por = np.full(g.num_nodes("review"), -1, dtype=np.int64)
    p, r = g.edges(etype=("paper", "has", "review"))
    por[r.numpy().astype(np.int64)] = p.numpy().astype(np.int64)
    return g.nodes["review"].data["row_id"].numpy().astype(np.int64), por


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--dataset", default="tune400_2type_paper")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
    df = df[df.Paper_id.isin(want)]
    words = {int(i): float(len(str(r).split())) for i, r in zip(df.index, df["review"])}
    src = {int(i): str(s) for i, s in zip(df.index, df["source"])}
    lab = {int(i): int(v) for i, v in zip(df.index, df["label"])}
    row_of_node, paper_of_node = paper_of_review(args.dataset)

    arms = {}
    for spec in args.arms:
        name, dirs = spec.split("=", 1)
        runs = []
        for d in dirs.split(","):
            dd = "saves/MECCH/%s/%s" % (args.dataset, d.strip())
            z = np.load(os.path.join(dd, "test_predictions.npz"), allow_pickle=False)
            nid = z["node_id"].astype(np.int64)
            runs.append({"dir": dd, "rows": row_of_node[nid], "papers": paper_of_node[nid],
                         "prob": z["prob"][:, 1].astype(np.float64), "label": z["label"].astype(np.int64)})
        arms[name] = runs

    def pair_mask(rows):
        return np.array([((lab[int(r)] == 1) and src[int(r)] == "concatenate")
                         or ((lab[int(r)] == 0) and src[int(r)] == "original_review") for r in rows])

    def matched_indices(rows, papers):
        # 贪心最近邻匹配：每条拼接假配一条未用过的真评审，按 log 词数距离
        fake = np.where(np.array([lab[int(r)] == 1 and src[int(r)] == "concatenate" for r in rows]))[0]
        real = np.where(np.array([lab[int(r)] == 0 and src[int(r)] == "original_review" for r in rows]))[0]
        used, keep = set(), []
        w = {i: np.log(max(words[int(rows[i])], 1.0)) for i in np.r_[fake, real]}
        for f in sorted(fake, key=lambda i: w[i]):
            best, bestd = None, 1e9
            for r in real:
                if r in used:
                    continue
                d = abs(w[f] - w[r])
                if d < bestd:
                    best, bestd = r, d
            if best is not None:
                used.add(best)
                keep += [f, best]
        return np.array(sorted(set(keep)), dtype=np.int64)

    print("=== 各臂在拼接假 vs 原始真这一对上的 AUC（全部该对行 / 长度匹配后）===")
    out = {"arms": {}, "compare": {}}
    for name, runs in arms.items():
        line = "  %-6s" % name
        per_seed_all, per_seed_match, match_n = [], [], 0
        for r in runs:
            mask = pair_mask(r["rows"])
            y, p = r["label"][mask], r["prob"][mask]
            keep = matched_indices(r["rows"][mask], r["papers"][mask])
            y2, p2 = y[keep], p[keep]
            match_n = len(y2)
            per_seed_all.append(float(roc_auc_score(y, p)))
            per_seed_match.append(float(roc_auc_score(y2, p2)))
            line += " | seed%s 全部 %.4f 匹配 %.4f" % (r["dir"].split("/")[-1], per_seed_all[-1], per_seed_match[-1])
        print(line)
        out["arms"][name] = {"auc_all": per_seed_all, "auc_matched": per_seed_match,
                             "matched_rows": match_n,
                             "mean_all": float(np.mean(per_seed_all)),
                             "mean_matched": float(np.mean(per_seed_match))}
    print()
    print("  均值：")
    for name, v in out["arms"].items():
        print("    %-6s 全部 %.4f | 长度匹配后 %.4f（匹配 %d 行）" % (
            name, v["mean_all"], v["mean_matched"], v["matched_rows"]))

    # 与 W1f 的配对差（长度匹配后），按论文分组重采样
    base = "W1f"
    for name, runs in arms.items():
        if name == base:
            continue
        d = [x - y for x, y in zip(out["arms"][name]["auc_matched"], out["arms"][base]["auc_matched"])]
        print()
        print("=== %s 对 %s（长度匹配后，逐 seed %s，均值 %+.4f）===" % (
            name, base, " ".join("%+.4f" % x for x in d), float(np.mean(d))))
        r0, b0 = runs[0], arms[base][0]
        mask = pair_mask(r0["rows"])
        rows, papers = r0["rows"][mask], r0["papers"][mask]
        keep = matched_indices(rows, papers)
        rows, papers = rows[keep], papers[keep]
        p_new = r0["prob"][mask][keep]
        p_base = b0["prob"][pair_mask(b0["rows"])][matched_indices(b0["rows"][pair_mask(b0["rows"])],
                                                                   b0["papers"][pair_mask(b0["rows"])])]
        y = r0["label"][mask][keep]
        groups = papers
        uniq = np.unique(groups)
        idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
        rng = np.random.RandomState(0)
        diffs = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by_group[g] for g in pick])
            if len(np.unique(y[idx])) < 2:
                continue
            diffs.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_base[idx]))
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print("   重采样区间 [%+.4f, %+.4f] | 为正 %.3f | 有效 %d 次" % (lo, hi, (diffs > 0).mean(), len(diffs)))
        out["compare"]["%s|%s" % (name, base)] = {
            "per_seed": d, "mean": float(np.mean(d)),
            "ci95": [float(lo), float(hi)], "share_positive": float((diffs > 0).mean()),
            "n_rows": int(len(y))}

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")
        print("\n写出 %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
