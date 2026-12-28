# T3.6 重画素材：论文表 3（关系消融，D 组）与图 5（超参数曲线 + 编码器/划分比例块）。
# 只读 run 总表，不训练。用法（本机即可）：
#   python t36_redraw.py --index "../results/p3_run_index_full.tsv" --out "../results/t36_redraw.json"

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np

KNOBS = ["lr", "hidden", "n_layers", "dropout", "weight_decay", "batch_size", "max_mp_length"]
BASE = {"lr": 0.005, "hidden": 4, "n_layers": 2, "dropout": 0.5,
        "weight_decay": 0.001, "batch_size": 128, "max_mp_length": 4}


def stat(vals):
    a = np.array([float(v) for v in vals if v not in (None, "", "None")], dtype=float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": round(float(a.mean()), 6),
            "sd": round(float(a.std(ddof=1)), 6) if a.size > 1 else None,
            "min": round(float(a.min()), 6), "max": round(float(a.max()), 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=os.path.join("..", "results", "p3_run_index_full.tsv"))
    ap.add_argument("--out", default=os.path.join("..", "results", "t36_redraw.json"))
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(args.index, encoding="utf-8"), delimiter="\t")
            if (r.get("status") or "") == "done"]
    print("载入 %d 个已完成 run" % len(rows))
    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "n_runs": len(rows)}

    # ===== 论文表 3 的重画素材：D 组关系消融（三类图，各 3 seed）+ 三类图基线 =====
    d_arms = ["M0|3t", "M0|3t|no_ewrite", "M0|3t|no_eabout", "M0|3t|no_ereview"]
    t3 = {}
    for arm in d_arms:
        sel = [r for r in rows if r["dataset"] == "all_3type_paper" and r["arm"] == arm]
        if not sel:
            continue
        t3[arm] = {"n": len(sel),
                   "seeds": sorted(int(r["seed"]) for r in sel),
                   "acc": stat([r["acc"] for r in sel]),
                   "auroc": stat([r["auroc"] for r in sel]),
                   "macro_f1": stat([r["macro_f1"] for r in sel]),
                   "epochs": stat([r["epochs"] for r in sel]),
                   "per_seed": {r["seed"]: {"acc": r["acc"], "auroc": r["auroc"]} for r in sel}}
    # 相对基线的差值（逐 seed 配对，只取共同 seed）
    if "M0|3t" in t3:
        base = {r["seed"]: r for r in rows if r["dataset"] == "all_3type_paper" and r["arm"] == "M0|3t"}
        for arm in d_arms[1:]:
            sel = [r for r in rows if r["dataset"] == "all_3type_paper" and r["arm"] == arm]
            d = [float(r["auroc"]) - float(base[r["seed"]]["auroc"]) for r in sel if r["seed"] in base]
            if d:
                t3.setdefault(arm, {})["delta_vs_base"] = stat(d)
    out["table3_relation_ablation"] = {
        "note": "论文表 3 的关系消融重画素材；三类图上各 3 seed；差值为同 seed 配对",
        "arms": t3}

    # ===== 论文图 5 的重画素材：主案配置上的单变量超参曲线 =====
    def is_base(a):
        # M4 主口径 + 全部旋钮在基准档
        if a.get("arm") != "M4" or a.get("dataset") != "all_2type_paper":
            return False
        try:
            return (abs(float(a["lr"]) - 0.005) < 1e-9 and abs(float(a["hidden"]) - 64) < 1e-9
                    and abs(float(a["mp"]) - 4) < 1e-9)
        except (TypeError, ValueError, KeyError):
            return False

    fig5 = defaultdict(lambda: defaultdict(list))
    base_vals = []
    for r in rows:
        if r["dataset"] != "all_2type_paper" or r["arm"] != "M4":
            continue
        if is_base(r):
            base_vals.append(r["auroc"])
        # 只看单变量偏离：从 provenance 的 run_args 拿不到全部旋钮时，用索引里的 lr/hidden/mp 三列
        for knob, col in (("lr", "lr"), ("hidden_dim", "hidden"), ("max_mp_length", "mp")):
            v = r.get(col)
            if v in (None, "", "None"):
                continue
            b = {"lr": "0.005", "hidden_dim": "64", "max_mp_length": "4"}[knob]
            if abs(float(v) - float(b)) > 1e-9:
                fig5[knob][str(v)].append(r["auroc"])
    out["figure5_hyperparams"] = {
        "note": "论文图 5 重画素材；主案配置单变量偏离；索引只带 lr/hidden/mp 三列，"
                "其余四个旋钮（n_layers/dropout/weight_decay/batch_size）需从 run_args.json 逐 run 读",
        "baseline": stat(base_vals),
        "curves": {k: {lv: stat(vv) for lv, vv in sorted(v.items())} for k, v in fig5.items()}}

    # ===== 编码器与训练集比例块（超参设置表的一部分，不能与主表并列） =====
    blocks = {}
    for ds in ["enc_minilm", "enc_bgebase", "enc_bgelarge",
               "all_2type_paper_r6020", "all_2type_paper_r8010"]:
        sel = [r for r in rows if r["dataset"] == ds]
        if sel:
            blocks[ds] = {"n": len(sel), "auroc": stat([r["auroc"] for r in sel]),
                          "acc": stat([r["acc"] for r in sel]),
                          "seeds": sorted(int(r["seed"]) for r in sel)}
    # 主口径三 seed 参照（all_2type_paper 的 dir 15/16/17；必须限定数据集，
    # 否则会把三类图/其他数据集里的 /15 /16 /17 混进来——第一次跑就踩了这个坑，均值被拖到 0.8818）
    ref = [r for r in rows if r["dataset"] == "all_2type_paper"
           and os.path.basename(r["dir"]) in ("15", "16", "17")]
    if ref:
        blocks["all_2type_paper(主口径,同 3 seed)"] = {
            "n": len(ref), "auroc": stat([r["auroc"] for r in ref]),
            "acc": stat([r["acc"] for r in ref]), "dirs": [r["dir"] for r in ref]}
    out["setting_table_blocks"] = {"note": "编码器与训练集比例块；改划分的块不与主表并列", "blocks": blocks}

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("写出 %s" % args.out)
    print("表 3 臂数 %d；图 5 旋钮 %s；设置表块 %d" %
          (len(t3), list(fig5.keys()), len(blocks)))


if __name__ == "__main__":
    main()
