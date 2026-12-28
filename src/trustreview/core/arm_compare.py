# 从 run 存档直接读数的对照脚本（不信任何 JSONL 索引）：
#   - seed / edge_weight / edge_feature 取自 run_args.json，指标取自 result.txt，并用 test_predictions.npz 重算核对
#   - 每个 run 按自己的 dataset 载入图，把测试节点映射到 CSV 行号与论文分组；跨图比较时按行号取交集配对
#   - 另给"只在能取到正文的那些测试行上"的指标（正文覆盖率不均匀时必须分开报）
#   - 给定比较对时，按论文分组做重采样区间
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python arm_compare.py --csv data/rebu_reviews/dataset0416_rebuttal.csv --sections data/sections/sections.jsonl \
#       --paper_list /workspace/trustreview/results/small400-sample.txt \
#       --arms "W1f=saves/MECCH/tune400_2type_paper/40,saves/MECCH/tune400_2type_paper/45" \
#       --compare "A|B" --out /workspace/trustreview/results/compare.json

import argparse
import json
import os
import re

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

import paper_text_probe as PTP


def read_result_txt(path):
    if not os.path.isfile(path):
        return {}
    txt = open(path, encoding="utf-8").read()
    return {k: float(v) for k, v in re.findall(r"^(Acc|AUROC|Macro-F1):\s*([\d.]+)", txt, re.M)}


def row_has_body_map(csv, sections, paper_list):
    df = pd.read_csv(csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    want = [ln.strip() for ln in open(paper_list, encoding="utf-8") if ln.strip()]
    # 保留原始 CSV 行号：图里的 review.row_id 是过滤前分配的原始行号，这里不能 reset_index 后再编号
    df = df[df.Paper_id.isin(want)]
    secs = PTP.load_papers(sections)
    body_papers = {p for p, v in secs.items() if len(v["body"].split()) > 0}
    return dict(zip(df.index.to_numpy().astype(int).tolist(), df["Paper_id"].isin(body_papers).tolist()))


def row_meta_map(csv, paper_list):
    # row_id -> (是否拼接假分型的成员, 该行是否属于"原始真 vs 拼接假"这一对, 是否属于"原始真 vs LLM 假")
    df = pd.read_csv(csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    want = [ln.strip() for ln in open(paper_list, encoding="utf-8") if ln.strip()]
    df = df[df.Paper_id.isin(want)]
    src = df["source"].astype(str)
    lab = df["label"].astype(int)
    concat = ((lab == 0) & (src == "original_review")) | ((lab == 1) & (src == "concatenate"))
    llm = ((lab == 0) & (src == "LLM")) | ((lab == 1) & (src == "LLM"))
    return dict(zip(df.index.to_numpy().astype(int).tolist(), zip(concat.tolist(), llm.tolist(), src.tolist())))


GRAPH_CACHE = {}


def graph_of(dataset):
    if dataset not in GRAPH_CACHE:
        glist, _ = dgl.load_graphs("data/%s/graph.bin" % dataset)
        g = glist[0]
        por = np.full(g.num_nodes("review"), -1, dtype=np.int64)
        p, r = g.edges(etype=("paper", "has", "review"))
        por[r.numpy().astype(np.int64)] = p.numpy().astype(np.int64)
        GRAPH_CACHE[dataset] = (g.nodes["review"].data["row_id"].numpy().astype(np.int64), por)
    return GRAPH_CACHE[dataset]


def load_run(run_dir, row_has_body, row_meta):
    a = json.load(open(os.path.join(run_dir, "run_args.json"), encoding="utf-8"))
    dataset = a.get("dataset")
    z = np.load(os.path.join(run_dir, "test_predictions.npz"), allow_pickle=False)
    nid = None
    for cand in ("node_id", "nid", "nids", "nodes"):
        if cand in z:
            nid = z[cand].astype(np.int64)
            break
    if nid is None:
        raise SystemExit("%s 的 test_predictions.npz 没有节点 id（键 %s）" % (run_dir, list(z.keys())))
    row_of_node, paper_of_node = graph_of(dataset)
    row_ids = row_of_node[nid]
    groups = paper_of_node[nid]
    label = z["label"].astype(np.int64)
    prob = z["prob"][:, 1].astype(np.float64)
    has_body = np.array([row_has_body.get(int(r), False) for r in row_ids], dtype=bool)
    in_concat = np.array([row_meta.get(int(r), (False, False, ""))[0] for r in row_ids], dtype=bool)
    in_llm = np.array([row_meta.get(int(r), (False, False, ""))[1] for r in row_ids], dtype=bool)
    source = np.array([row_meta.get(int(r), (False, False, ""))[2] for r in row_ids])
    return {"dir": run_dir, "dataset": dataset, "seed": a.get("seed"),
            "edge_weight": os.path.basename(str(a.get("edge_weight"))),
            "edge_feature": os.path.basename(str(a.get("edge_feature"))),
            "feature_cols": a.get("edge_feature_cols"),
            "result_txt": read_result_txt(os.path.join(run_dir, "result.txt")),
            "row_ids": row_ids, "groups": groups, "label": label, "prob": prob,
            "has_body": has_body, "in_concat": in_concat, "in_llm": in_llm, "source": source}


def metrics(labels, scores):
    if len(labels) == 0 or len(set(labels.tolist())) < 2:
        return {"n": int(len(labels)), "auroc": None, "acc": None, "macro_f1": None}
    pred = (scores >= 0.5).astype(np.int64)
    return {"n": int(len(labels)), "auroc": float(roc_auc_score(labels, scores)),
            "acc": float((pred == labels).mean()),
            "macro_f1": float(f1_score(labels, pred, average="macro"))}


def mask_of(run, scope):
    if scope == "全测试集":
        return np.ones(len(run["label"]), dtype=bool)
    if scope == "有正文行":
        return run["has_body"]
    if scope == "拼接假分型":
        return run["in_concat"]
    raise ValueError(scope)


SCOPES = ("全测试集", "有正文行", "拼接假分型")


def aligned(A, B, scope):
    # 按 CSV 行号取交集，并检查标签一致；再按 scope 同时过滤两侧
    ia = {int(r): i for i, r in enumerate(A["row_ids"])}
    ib = {int(r): i for i, r in enumerate(B["row_ids"])}
    shared = sorted(set(ia) & set(ib))
    ka = np.array([ia[r] for r in shared], dtype=np.int64)
    kb = np.array([ib[r] for r in shared], dtype=np.int64)
    if not np.array_equal(A["label"][ka], B["label"][kb]):
        raise SystemExit("两个 run 在共同行上的标签不一致，拒绝配对")
    keep = mask_of(A, scope)[ka] & mask_of(B, scope)[kb]
    return ka[keep], kb[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--sections", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--arms", nargs="+", required=True, help='形如 "W1f=saves/.../40,saves/.../45"（完整路径）')
    ap.add_argument("--compare", nargs="*", default=[], help='形如 "A|B"')
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    row_has_body = row_has_body_map(args.csv, args.sections, args.paper_list)
    row_meta = row_meta_map(args.csv, args.paper_list)
    arms = {}
    for spec in args.arms:
        name, dirs = spec.split("=", 1)
        arms[name] = [load_run(d.strip(), row_has_body, row_meta) for d in dirs.split(",") if d.strip()]

    print("=== 逐个 run 的溯源与指标（result.txt 为准，重算值交叉核对）===")
    out = {"arms": {}, "compare": {}}
    for name, runs in arms.items():
        for r in runs:
            m_all = metrics(r["label"], r["prob"])
            m_body = metrics(r["label"][r["has_body"]], r["prob"][r["has_body"]])
            m_concat = metrics(r["label"][r["in_concat"]], r["prob"][r["in_concat"]])
            print("  %-10s seed=%-3s %-8s %-22s | result.txt Acc %.4f AUROC %.4f F1 %.4f | 重算 %.4f / %.4f | 拼接假AUC %s | 有正文 n=%d AUC %s"
                  % (name, r["seed"], r["dataset"], str(r["feature_cols"]),
                     r["result_txt"].get("Acc", float("nan")), r["result_txt"].get("AUROC", float("nan")),
                     r["result_txt"].get("Macro-F1", float("nan")), m_all["acc"], m_all["auroc"],
                     "None" if m_concat["auroc"] is None else "%.4f" % m_concat["auroc"],
                     m_body["n"], "None" if m_body["auroc"] is None else "%.4f" % m_body["auroc"]))
            out["arms"].setdefault(name, []).append({
                "dir": r["dir"], "dataset": r["dataset"], "seed": r["seed"],
                "edge_weight": r["edge_weight"], "edge_feature": r["edge_feature"],
                "feature_cols": r["feature_cols"],
                "result_txt": r["result_txt"], "recomputed_all": m_all,
                "recomputed_body_subset": m_body, "recomputed_concat_pair": m_concat})

    print("\n=== 各臂均值（全测试集 / 有正文行 / 拼接假分型）===")
    for name, runs in arms.items():
        line = "  %-10s" % name
        for scope in SCOPES:
            aucs, accs, f1s = [], [], []
            for r in runs:
                m = mask_of(r, scope)
                mm = metrics(r["label"][m], r["prob"][m])
                if mm["auroc"] is not None:
                    aucs.append(mm["auroc"]); accs.append(mm["acc"]); f1s.append(mm["macro_f1"])
            line += " | %s AUC %.4f Acc %.4f F1 %.4f" % (
                scope, float(np.mean(aucs)), float(np.mean(accs)), float(np.mean(f1s)))
        print(line)

    for comp in args.compare:
        a_name, b_name = comp.split("|")
        A = {r["seed"]: r for r in arms[a_name]}
        B = {r["seed"]: r for r in arms[b_name]}
        shared = sorted(set(A) & set(B))
        print("\n=== %s 对 %s（共同 seed %s）===" % (a_name, b_name, shared))
        if not shared:
            print("   没有共同 seed")
            continue
        entry = {"shared_seeds": shared}
        for scope in SCOPES:
            for metric in ("auroc", "acc", "macro_f1"):
                d = []
                for s in shared:
                    ka, kb = aligned(A[s], B[s], scope)
                    if len(set(A[s]["label"][ka].tolist())) < 2:
                        continue
                    ma = metrics(A[s]["label"][ka], A[s]["prob"][ka])
                    mb = metrics(B[s]["label"][kb], B[s]["prob"][kb])
                    d.append(ma[metric] - mb[metric])
                if not d:
                    continue
                print("   %-8s %-9s 逐 seed %s | 均值 %+.4f | 正号 %d/%d"
                      % (scope, metric, " ".join("%+.4f" % x for x in d), float(np.mean(d)),
                         sum(1 for x in d if x > 0), len(d)))
                entry.setdefault(scope, {})[metric] = {
                    "per_seed": d, "mean": float(np.mean(d)),
                    "n_positive": int(sum(1 for x in d if x > 0)), "n": len(d)}
            s0 = shared[0]
            ka, kb = aligned(A[s0], B[s0], scope)
            y = A[s0]["label"][ka]
            if len(set(y.tolist())) < 2:
                continue
            groups = A[s0]["groups"][ka]
            idx_by_group = {g: np.where(groups == g)[0] for g in np.unique(groups)}
            keys = np.array(sorted(idx_by_group))
            rng = np.random.RandomState(0)
            diffs = []
            for _ in range(args.n_boot):
                pick = rng.choice(len(keys), size=len(keys), replace=True)
                idx = np.concatenate([idx_by_group[keys[k]] for k in pick])
                if len(set(y[idx].tolist())) < 2:
                    continue
                diffs.append(roc_auc_score(y[idx], A[s0]["prob"][ka][idx])
                             - roc_auc_score(y[idx], B[s0]["prob"][kb][idx]))
            diffs = np.array(diffs)
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            print("   %-8s AUROC 重采样(seed %s, 论文分组, n=%d) 均值 %+.4f | 区间 [%+.4f, %+.4f] | 为正 %.3f"
                  % (scope, s0, len(y), diffs.mean(), lo, hi, (diffs > 0).mean()))
            entry.setdefault(scope, {})["bootstrap_auroc"] = {
                "seed": s0, "n_rows": int(len(y)), "mean": float(diffs.mean()),
                "ci95": [float(lo), float(hi)], "share_positive": float((diffs > 0).mean())}
        out["compare"][comp] = entry

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")
        print("\n写出 %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
