# T4.4/T4.5 汇总。口径（方案 §5 的 T4.4/T4.5）：
#   * 阈值 = **每个冻结 run 在验证集上自己选定的那个阈值**（0.05~0.95 网格上取验证集准确率最高的点），
#     同一阈值同时用于该 run 在该格上的变体行与对照行 —— 即"验证集上选定的同一个阈值"；
#   * 对照 = **同一批 base_id 上未被改动的原始行**，其概率取同一冻结 run 在**主图**上的预测，因此
#     对照与变体只差"文本是否被替换"。六主格与合法异质格的 base 行都是测试侧原始真评审（label=0/original_review），
#     对照率即误伤率；**allfake_paper 格例外**：它把"有基础评审的论文"的**全部行**都替换，base 行里混着
#     既有假评审与 LLM 行，故那格的对照率不是误伤率，必须同时报 base 行的标签/来源构成与"仅 label0/original"子集；
#   * 区间按**基础评审**重采样（配对设计；另给按论文重采样的稳健性版本）；
#   * 四个内部一致性量（gap/halfsim/spread/oddgap）在每个格上报 raw 与论文内 z 两版分布（变体行与对照行并列）；
#   * 10% 档只如实报数，不写"有效"；合法异质格单独给结论。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python t44_analyze.py --probs ~/trustreview/results/t44_probs --mix ~/trustreview/results/graded_mix.jsonl \
#       --p2_probs ~/trustreview/results/p2_probs --p3_probs ~/trustreview/results/p3_probs \
#       --csv data/rebu_reviews/dataset0416_rebuttal.csv --feat_dir data/arm_weights \
#       --out ~/trustreview/results/t44_t45.json

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

CELLS = ("block_p10", "block_p25", "block_p50", "interleave_p10", "interleave_p25",
         "interleave_p50", "legit_hetero_p25", "allfake_paper")
QUANTS = ("gap", "halfsim", "spread", "oddgap")
FNAME = re.compile(r"^(?P<cell>[a-z0-9_]+)(?:@(?P<arm>[a-z0-9_]+))?__(?P<dir>.+)\.npz$")


def val_threshold(prob, mask_val, label):
    # 在 0.05~0.95 的网格上取验证集准确率最高的阈值（与主表/主图口径一致）
    p, y = prob[mask_val], label[mask_val]
    cand = np.linspace(0.05, 0.95, 91)
    accs = [accuracy_score(y, (p >= t).astype(int)) for t in cand]
    return float(cand[int(np.argmax(accs))])


def boot_ci(d, c, n_boot=1000, seed=0):
    # d/c: dict[簇] -> 该簇（跨 seed 平均后）的检测率 / 对照率；返回 Δ 的 95% 区间
    ks = sorted(d)
    dv, cv = np.array([d[k] for k in ks], float), np.array([c[k] for k in ks], float)
    rng = np.random.RandomState(seed)
    reps = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.randint(0, len(ks), len(ks))
        reps[i] = dv[pick].mean() - cv[pick].mean()
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def thr_src(arm, seed, dirname, args):
    # 该臂这次冻结 run 的"主图概率 + 三侧掩码"来源：M4 走 p2_probs（按 seed 命名），
    # E 组两臂走 p3_probs（命名是 t44_score.py 的 <tag>__<目录号>.npz）
    if arm in ("", None):
        return os.path.join(args.p2_probs, "M4_s%d.npz" % seed)
    return os.path.join(args.p3_probs, "%s__%s.npz" % (arm, dirname))


def qstats(vals):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    return {"n": int(v.size), "mean": round(float(v.mean()), 6), "median": round(float(np.median(v)), 6),
            "std": round(float(v.std(ddof=1)), 6) if v.size > 1 else None,
            "p10": round(float(np.percentile(v, 10)), 6), "p90": round(float(np.percentile(v, 90)), 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--mix", required=True)
    ap.add_argument("--p2_probs", required=True)
    ap.add_argument("--p3_probs", required=True)
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--feat_dir", default="data/arm_weights")
    ap.add_argument("--main_dataset", default="all_2type_paper")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    lab_row = df["label"].astype(int).tolist()
    src_row = df["source"].astype(str).tolist()

    # 目录号 -> seed（一律从 run_args.json 认领，不看目录新旧）
    seed_of_dir = {}
    for d in sorted(glob.glob("saves/MECCH/%s/*" % args.main_dataset)):
        ra = os.path.join(d, "run_args.json")
        if os.path.exists(ra):
            with open(ra, encoding="utf-8") as fh:
                seed_of_dir[os.path.basename(d)] = int(json.load(fh).get("seed", -1))

    # 掺半集：每格的 base_id（= 被替换的那一行）与它所属论文
    cell_base, cell_paper, seen = defaultdict(list), {}, defaultdict(set)
    for ln in open(args.mix, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        c, b = r["cell"], int(r["base_id"])
        if b in seen[c]:
            continue
        seen[c].add(b)
        cell_base[c].append(b)
        cell_paper[(c, b)] = str(r.get("paper_id") or r.get("donor_paper_id"))

    out = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "protocol": {
               "threshold": "每个冻结 run 在验证集上选定的同一阈值（0.05~0.95 网格取 val 准确率最高）",
               "control": "同一批 base_id 上未改动的原始行，概率取同一 run 在**主图**上的预测",
               "interval": "按基础评审 cluster bootstrap 1000 次（配对）；另给按论文聚类的稳健性区间",
               "label_caveat": "格内变体行的 CSV 标签仍是 0（只换文本不换标签），因此'检测率'是"
                               "**内容被改动后被判假的比例**；净效应看 Δ。allfake_paper 格的 base 行混有 "
                               "label=1 与 LLM 行，其对照率不是误伤率，须连同 base_row_composition 一起读"},
           "cells": {}, "T4_5_paper_level": {}}

    ctrl_cache = {}
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(args.probs, "*.npz"))):
        m = FNAME.match(os.path.basename(f))
        if not m:
            print("  [跳过] 文件名不合规 %s" % f)
            continue
        groups[(m.group("cell"), m.group("arm") or "")].append((m.group("dir"), f))

    for (cell, arm) in sorted(groups):
        if cell not in CELLS:
            continue
        bids = list(cell_base.get(cell, []))
        if not bids:
            out["cells"]["%s@%s" % (cell, arm)] = {"status": "掺半集里没有这一格"}
            continue
        det_seed, ctrl_seed, thr_seed, used, miss = {}, {}, {}, None, []
        for dname, f in groups[(cell, arm)]:
            seed = seed_of_dir.get(dname, -1)
            src = thr_src(arm, seed, dname, args)
            if not os.path.exists(src):
                miss.append("阈值来源缺失 %s" % src)
                continue
            if src not in ctrl_cache:
                z = np.load(src, allow_pickle=False)
                ctrl_cache[src] = (z["prob"].astype(np.float64), z["label"].astype(np.int64),
                                   z["mask_val"].astype(bool))
            cp, cl, cm = ctrl_cache[src]
            thr = val_threshold(cp, cm, cl)
            z = np.load(f, allow_pickle=False)
            pos = {int(r): i for i, r in enumerate(z["row_id"].astype(np.int64))}
            prob = z["prob"].astype(np.float64)
            if used is None:
                used = [b for b in bids if b in pos]
            det_seed[seed] = np.array([1 if prob[pos[b]] >= thr else 0 for b in used], float)
            ctrl_seed[seed] = np.array([1 if cp[b] >= thr else 0 for b in used], float)
            thr_seed[seed] = round(thr, 6)
        if not det_seed:
            rec = {"status": "缺可用打分产物", "missing": miss[:3], "n_variants": len(bids)}
            out["cells"]["%s@%s" % (cell, arm)] = rec
            print("  %-22s [跳过] 缺阈值来源（%d 个 run），例如 %s"
                  % ("%s@%s" % (cell, arm), len(miss), miss[0] if miss else "-"), flush=True)
            continue

        comp = defaultdict(int)
        for b in used:
            comp["%d|%s" % (lab_row[b], src_row[b])] += 1
        keep_sub = np.array([lab_row[b] == 0 and src_row[b] == "original_review" for b in used], bool)

        det_rate = {s: float(v.mean()) for s, v in det_seed.items()}
        ctrl_rate = {s: float(v.mean()) for s, v in ctrl_seed.items()}
        rates, crates = np.array(list(det_rate.values())), np.array(list(ctrl_rate.values()))
        # 按基础评审配对：先对 seed 求平均，再按簇重采样
        db = {b: float(np.mean([det_seed[s][i] for s in det_seed])) for i, b in enumerate(used)}
        cb = {b: float(np.mean([ctrl_seed[s][i] for s in ctrl_seed])) for i, b in enumerate(used)}
        lo, hi = boot_ci(db, cb, args.n_boot)
        pv = defaultdict(list)
        for i, b in enumerate(used):
            pv[cell_paper.get((cell, b), str(b))].append(b)
        plo, phi = boot_ci({k: float(np.mean([db[b] for b in v])) for k, v in pv.items()},
                           {k: float(np.mean([cb[b] for b in v])) for k, v in pv.items()}, args.n_boot)

        rec = {"n_variants": len(used), "n_base_rows_in_mix": len(bids), "n_papers": len(pv),
               "n_seed": len(det_seed), "seeds": sorted(det_seed),
               "val_thr_per_seed": {str(s): thr_seed[s] for s in sorted(thr_seed)},
               "run_dirs": sorted({d for d, _ in groups[(cell, arm)]}),
               "base_row_composition": dict(comp),
               "detection_rate_mean": round(float(rates.mean()), 6),
               "detection_rate_sd": round(float(rates.std(ddof=1)), 6) if rates.size > 1 else None,
               "detection_rate_per_seed": [round(float(x), 6) for x in rates],
               "control_rate_mean": round(float(crates.mean()), 6),
               "control_rate_sd": round(float(crates.std(ddof=1)), 6) if crates.size > 1 else None,
               "control_rate_per_seed": [round(float(x), 6) for x in crates],
               "delta_paired_mean": round(float(rates.mean() - crates.mean()), 6),
               "delta_ci95_by_base_review": [round(lo, 6), round(hi, 6)],
               "delta_ci95_by_paper": [round(plo, 6), round(phi, 6)]}
        # 只有 base 行不全是 label0/original 时（目前只有 allfake_paper），另给"仅原始真"子集的净效应
        if not keep_sub.all() and keep_sub.any():
            dsub = np.array([det_seed[s][keep_sub].mean() for s in det_seed])
            csub = np.array([ctrl_seed[s][keep_sub].mean() for s in ctrl_seed])
            rec["orig_real_subset"] = {
                "n": int(keep_sub.sum()),
                "detection_rate_mean": round(float(dsub.mean()), 6),
                "control_rate_mean": round(float(csub.mean()), 6),
                "delta_mean": round(float(dsub.mean() - csub.mean()), 6)}
        if miss:
            rec["missing"] = miss[:3]
        out["cells"]["%s@%s" % (cell, arm)] = rec
        msg = ("  %-22s n=%-4d 检测 %.4f  对照 %.4f  Δ=%+.4f [%+.4f, %+.4f]  %d seed"
               % ("%s@%s" % (cell, arm), len(used), rec["detection_rate_mean"], rec["control_rate_mean"],
                  rec["delta_paired_mean"], lo, hi, len(det_seed)))
        if "orig_real_subset" in rec:
            msg += "  仅原始真(n=%d) Δ=%+.4f" % (rec["orig_real_subset"]["n"], rec["orig_real_subset"]["delta_mean"])
        print(msg, flush=True)

        # 格内四个量的 raw/z 分布（变体行与对照行并列）
        fp = os.path.join(args.feat_dir, "t44_%s.npz" % cell)
        if os.path.exists(fp):
            zz = np.load(fp, allow_pickle=False)
            fpos = {int(r): i for i, r in enumerate(zz["row_id"].astype(np.int64))}
            idx = [fpos[b] for b in used if b in fpos]
            q = {}
            for k in QUANTS:
                for suf, tag in (("", "z"), ("_raw", "raw")):
                    key = k + suf
                    if key in zz.files:
                        q["%s_%s" % (k, tag)] = qstats(zz[key].astype(np.float64)[idx])
            rec["quantity_distribution_on_variants"] = q
        else:
            rec["quantity_distribution_on_variants"] = {"status": "缺 %s" % fp}

    # T4.5：全假论文格 —— 论文级（该投稿至少一条评审被判假）与行级同时给出，逐臂各算一遍
    pvout = {}
    for (cell, arm) in sorted(groups):
        if cell != "allfake_paper":
            continue
        bids = list(cell_base.get(cell, []))
        by_paper = defaultdict(list)
        for b in bids:
            by_paper[cell_paper.get((cell, b), str(b))].append(b)
        rows = []
        for dname, f in groups[(cell, arm)]:
            seed = seed_of_dir.get(dname, -1)
            src = thr_src(arm, seed, dname, args)
            if not os.path.exists(src):
                continue
            if src not in ctrl_cache:
                z = np.load(src, allow_pickle=False)
                ctrl_cache[src] = (z["prob"].astype(np.float64), z["label"].astype(np.int64),
                                   z["mask_val"].astype(bool))
            cp, cl, cm = ctrl_cache[src]
            thr = val_threshold(cp, cm, cl)
            z = np.load(f, allow_pickle=False)
            pos = {int(r): i for i, r in enumerate(z["row_id"].astype(np.int64))}
            prob = z["prob"].astype(np.float64)
            vp = {b: prob[pos[b]] for b in bids if b in pos}
            flagged, ctrl_flag = 0, 0
            for p, bs in by_paper.items():
                vs = [vp[b] for b in bs if b in vp]
                cs = [cp[b] for b in bs if b in pos]
                if vs and max(vs) >= thr:
                    flagged += 1
                if cs and max(cs) >= thr:
                    ctrl_flag += 1
            rows.append({"seed": seed, "run_dir": dname, "val_thr": round(thr, 6), "n_papers": len(by_paper),
                         "paper_level_detection": round(flagged / len(by_paper), 6),
                         "paper_level_control": round(ctrl_flag / len(by_paper), 6),
                         "row_level_detection": round(float(np.mean([vp[b] >= thr for b in vp])), 6)})
        if rows:
            pvout["allfake_paper@%s" % arm] = {
                "per_seed": rows,
                "n_papers": rows[0]["n_papers"],
                "paper_level_mean": round(float(np.mean([r["paper_level_detection"] for r in rows])), 6),
                "paper_level_control_mean": round(float(np.mean([r["paper_level_control"] for r in rows])), 6),
                "row_level_mean": round(float(np.mean([r["row_level_detection"] for r in rows])), 6),
                "threshold_rule": "该论文任一评审概率 >= 该 run 的验证集阈值即视为被标出"}
    out["T4_5_paper_level"] = pvout

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
