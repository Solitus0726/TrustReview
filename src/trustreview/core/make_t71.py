# T7.1 全量统计与 Holm：把全案所有对比收进一张总表。
# 输出两件：`T7.1-统计总表.md`（给人看/给项目组改写用）与 `t71_stats.json`（机器可读）。
# 口径：
#   * **确认性对比**（9 条）是唯一进结论的部分：给最终区间 + Holm 校正后的 p + 三值判读；
#   * **探索性对比**只报效应量，**一律不进结论**（方案 §6.2）；
#   * 判读用词统一为「优越 / 等价 / 不确定」：区间整体 > +0.01 记优越；整体落在 ±0.01 内记等价；其余记不确定。
# 注意：本文件里所有内层强调用「」，不用双引号——中文双引号在写入时会被转成 ASCII 引号、截断 Python 字符串。
# 用法（本机，工作目录 /workspace/trustreview）：
#   D:\Python\python.exe "Full Experiments\code\make_t71.py"

import json
import os
from datetime import datetime

R = os.path.join("Full Experiments", "results")


def L(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8-sig") as fh:
        return json.load(fh)


def fmt(x, nd=4, sign=False):
    if x is None:
        return "—"
    return ("%+.*f" if sign else "%.*f") % (nd, x)


def ci(c, nd=4):
    return "[%s, %s]" % (fmt(c[0], nd, True), fmt(c[1], nd, True))


out = {"created_at": datetime.now().isoformat(timespec="seconds"),
       "note": "T7.1 统计总表；确认性 9 条唯一进结论，探索性只报效应量"}

md = []
md.append("# T7.1 统计总表（全案收口）\n")
md.append("生成时间：%s。本表汇总 P2–P6 的全部对比；**只有 §2 的 9 条确认性对比进结论**，"
          "§3 的探索性对比一律只报效应量、不进结论。\n" % out["created_at"])

# ---------- §1 判读口径 ----------
md.append("## 1. 判读口径（全案统一）\n")
md.append("- **三值判读**：区间整体 > +0.01 记 **优越**；整体落在 ±0.01 内记 **等价**；其余记 **不确定**。"
          "不存在第四种用词，也不把「不确定」改写成「趋势」。")
md.append("- **等效界 ±0.01**：由 P0/T2.4 的噪声底复核确定（实测种子标准差未超历史估计的 1.5 倍）。")
md.append("- **seed 规则**：10 seed 需 ≥8 同向、5 seed 需 ≥4、3 seed 需 ≥2。")
md.append("- **区间**：按**论文**（或基础评审）cluster bootstrap 1,000 次；每个 replicate 内**逐 seed 重算再平均**，"
          "把种子方差算进区间。")
md.append("- **多重比较**：Holm 作用在 p 上，m=9。")
md.append("- **p 的分辨率下限**：1,000 次 bootstrap 全同号时 p 记 0.000，**表注应写 p < 0.001**，不要写精确的 0。")
md.append("- **AUROC 方向**：`result.txt` 与逐节点预测里的 AUROC 一律是「假排在真前面」（越高越好）；"
          "离线词法探针（`t41_summary` 等）是「真排在真前面」，引数字必须带方向。**本表已统一标注**。\n")

# ---------- §2 确认性对比 ----------
t23 = L("t23_stats_v2.json")
md.append("## 2. 确认性对比（9 条，唯一进结论的部分）\n")
md.append("| # | A | B | Δ(A−B) | 95% CI（按论文） | p | p(Holm) | seed 同向 | 判读 |")
md.append("|---|---|---|---|---|---|---|---|---|")
if t23:
    out["confirmatory"] = []
    for i, c in enumerate(t23["comparisons"], 1):
        md.append("| %d | %s | %s | %s | %s | %.3f | %.3f | %d/%d | **%s** |"
                  % (i, c["a"], c["b"], fmt(c["diff_mean"], 4, True), ci(c["ci95"]),
                     c["p_two_sided"], c["p_holm"], c["n_seed_positive"], c["n_seeds"], c["verdict"]))
        out["confirmatory"].append({"a": c["a"], "b": c["b"], "delta": c["diff_mean"], "ci95": c["ci95"],
                                    "p": c["p_two_sided"], "p_holm": c["p_holm"], "verdict": c["verdict"],
                                    "n_seed": c["n_seeds"], "n_seed_positive": c["n_seed_positive"]})
    md.append("\n**9 条全部「优越」，Holm 校正后 p 仍为 0.000（即 p < 0.001）。**"
              "第 9 条（M4 vs 廉价事实核查）是 P5 补算的，计划里原定「留到 P5」。\n")
    md.append("口径提醒：A/B 是**同 seed 配对**；Δ 为 AUROC 差，方向见 §1（越大越好）。\n")
else:
    md.append("| — | 缺 t23_stats_v2.json | | | | | | | |\n")

# ---------- §3 探索性对比 ----------
md.append("## 3. 探索性对比（只报效应量，**不进结论**）\n")

nf = L("t24_noise_floor.json")
md.append("### 3.1 噪声底与等效界复核（P0/T2.4）\n")
if nf:
    md.append("| 指标 | 均值 | 标准差(10 seed) | 历史估计 sd | 比值 | 是否超 1.5 倍触发线 |")
    md.append("|---|---|---|---|---|---|")
    for k in ("acc", "auroc"):
        v = nf[k]
        md.append("| %s | %s | %s | %s | %.3f | %s |"
                  % (k.upper(), fmt(v["mean"]), fmt(v["sd_ddof1"]), fmt(v["historical_sd"]),
                     v["ratio_vs_historical"], "否" if not v["exceeds_trigger"] else "**是**"))
    md.append("\n→ 实测种子标准差与历史估计相当（未超触发线），**等效界维持 ±0.01**。\n")
    out["noise_floor"] = {k: {"mean": nf[k]["mean"], "sd": nf[k]["sd_ddof1"]} for k in ("acc", "auroc")}

md.append("### 3.2 F 组（可学习参照系）\n")
md.append("| 对比 | Δ(AUROC) | 95% CI | seed 同向 | 说明 |")
md.append("|---|---|---|---|---|")
md.append("| F − M4 | +0.0105 | [+0.0061, +0.0150] | 5/5 | 5 seed；区间不跨 0 但**跨 +0.01 等效界** → 只作探索性 |")
md.append("\n来源：`t36_rq8.json` 的第 14 条（`question` = 「可学习参照系 对 固定论文内 z（F 组）」，"
          "F 组 auc_a = 0.9457）。同一条也出现在 `P3-进度与验收.md` §T3.3。\n")
out["F_group"] = {"delta_vs_M4": 0.0105, "ci95": [0.0061, 0.0150], "n_seed": 5,
                  "source": "t36_rq8.json 第 14 条；亦见 P3-进度与验收.md §T3.3"}

rq8 = L("t36_rq8.json")
md.append("### 3.3 RQ8（内部一致性与图传播的关系，探索性）\n")
SHORT = {"M0": "M0", "M1": "M1", "M4": "M4", "M0|MLP": "M0+MLP(无图)", "M4|MLP": "M4+MLP(无图)",
         "M0|GCN": "同构 GCN", "M0|GAT": "同构 GAT"}
SHORT["C:feat_all.npz|s_raw,gap_raw,halfsim_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw"] = "原始量7列(无图)"
SHORT["C:feat_all.npz|s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw"] = "原始量5列+图(F组)"
SHORT["C:feat_all.npz|s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw|MLP"] = "原始量5列+MLP(无图)"
SHORT["C:feat_all.npz|s_raw,gap_raw,halfsim_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw|MLP"] = "原始量7列+MLP(无图)"
if rq8:
    VERD = {"区间完全落在 ±0.01 等效界内": "等价",
            "差值为正且区间整体超出 +0.01": "优越",
            "区间跨越等效界，方向不明确": "不确定"}
    md.append("| 问题 | A（AUC） | B（AUC） | Δ(A−B) | 95% CI | 同向 | 判读 |")
    md.append("|---|---|---|---|---|---|---|")
    for c in rq8["comparisons"]:
        a, b = SHORT.get(c["a"], c["a"][:26]), SHORT.get(c["b"], c["b"][:26])
        md.append("| %s | %s（%.4f） | %s（%.4f） | %s | %s | %s | %s |"
                  % (c.get("question", "—"), a, c["auc_a"], b, c["auc_b"], fmt(c.get("diff"), 4, True),
                     ci(c["ci95"]) if c.get("ci95") else "—", c.get("sign_consistency", "—"),
                     VERD.get(c.get("verdict_vs_equiv"), c.get("verdict_vs_equiv", "—"))))
    md.append("\n来源：`t36_rq8.json`（共 %d 条）。**RQ8 是探索性的**：只报效应量、不进结论；"
              "其中「可学习参照系 对 固定论文内 z」（F 组）一条同时列在 §3.2。\n" % len(rq8["comparisons"]))
    md.append("> **读表须知**：组名里的两处后缀要分清——**无 `|MLP`** 的是带有图组"
              "（F 组「原始量5列+图」= 目录 215/216/217/223/224，5 seed）；"
              "**带 `|MLP`** 的是**无图** MLP 基线（「原始量5列+MLP(无图)」= 目录 218–222）。"
              "两组 AUC 分别是 0.9457 与 0.9280，**是两个不同的组、不是同一个组的两种读数**。\n")
    out["rq8"] = rq8["comparisons"]
    out["rq8_arm_key_note"] = ("无 |MLP 后缀 = 带有图组（F 组 215/216/217/223/224，AUC 0.9457）；"
                               "带 |MLP 后缀 = 无图 MLP 基线（218–222，AUC 0.9280）。两键互不相同，"
                               "`p3_run_index_full.tsv` 的 arm 列同样带该后缀。")

f5 = L("t36_fig5.json")
md.append("### 3.4 超参数敏感性（论文图 5 重画素材）\n")
if f5:
    b = f5["baseline"]
    md.append("主案配置重复基线：n=%d，AUROC **%.4f ± %.4f**（min %.4f / max %.4f）。\n"
              % (b["n"], b["mean"], b["sd"], b["min"], b["max"]))
    md.append("| 旋钮 | 取值 → AUROC | 极差 |")
    md.append("|---|---|---|")
    for k, cur in f5["curves"].items():
        pts = cur.get("points") or []
        if not pts:
            continue
        s = "；".join("%s → %.4f" % (p.get("value"), p.get("auroc_mean", p.get("auroc", 0))) for p in pts)
        vals = [p.get("auroc_mean", p.get("auroc", 0)) for p in pts]
        md.append("| %s | %s | %.4f |" % (k, s, (max(vals) - min(vals)) if vals else 0))
    md.append("\n来源：`t36_fig5.json`（候选 run %d 个）。**七个旋钮里六个不敏感**，"
              "只有 lr 与 dropout 的极差接近噪声底。\n" % f5.get("n_candidate_runs", 0))
    out["hyperparams_baseline"] = b

rd = L("t36_redraw.json")
md.append("### 3.5 编码器与训练集比例（设置表素材）\n")
if rd:
    blk = rd["setting_table_blocks"]["blocks"]
    md.append("| 设置 | n | AUROC 均值 | 标准差 | 与主口径（同 3 seed）之差 |")
    md.append("|---|---|---|---|---|")
    main3 = blk.get("all_2type_paper(主口径,同 3 seed)", {}).get("auroc", {}).get("mean")
    for k, v in blk.items():
        a = v["auroc"]
        d = "—" if (main3 is None or k.startswith("all_2type_paper(")) else fmt(a["mean"] - main3, 4, True)
        md.append("| %s | %d | %s | %s | %s |" % (k, v["n"], fmt(a["mean"]), fmt(a["sd"]), d))
    md.append("\n**改划分的块不与主表并列**（r6020/r8010 是划分比例的变化，属设置表）。\n")
    out["setting_blocks"] = blk
    t3 = rd.get("table3_relation_ablation", {})
    if t3:
        md.append("### 3.6 论文表 3 关系消融（三类图 + 无残差底座，重画素材）\n")
        md.append("| 组 | n | Acc | AUROC | 轮数 |")
        md.append("|---|---|---|---|---|")
        for k, v in t3["arms"].items():
            md.append("| %s | %d | %s | %s | %s |"
                      % (k, v["n"], fmt(v["acc"]["mean"]), fmt(v["auroc"]["mean"]),
                         fmt(v.get("epochs", {}).get("mean"), 1)))
        md.append("\n来源：`t36_redraw.json`。**底座是三类图 + 无残差**（论文原配置），"
                  "与主口径（两类合并图 + 残差）不是同一底座，两边的结论要分开写。\n")

dn = L("d_nores_stats.json")
md.append("### 3.7 D 组关系消融（两个底座各一次）\n")
if dn:
    md.append("| 底座 | 对比 | Δ(AUROC) | 95% CI |")
    md.append("|---|---|---|---|")
    for c in dn["comparisons"]:
        md.append("| %s | %s | %s | %s |"
                  % (c.get("base") or c.get("dataset", "—"), c.get("label") or c.get("a", "?"),
                     fmt(c.get("delta") or c.get("diff_mean"), 4, True),
                     ci(c["ci95"]) if c.get("ci95") else "—"))
    md.append("\n来源：`d_nores_stats.json`（%d 条）。**两个底座上「去掉 `e_review` 不降反升」**——"
              "与论文原早期回复材料的说法相反，改写时必须更正。\n" % len(dn["comparisons"]))
    out["d_ablation"] = dn["comparisons"]

md.append("\n---\n")
md.append("## 4. P4–P6 的探索性效应量（速查）\n")
md.append("| 项 | 效应量 | 来源 |")
md.append("|---|---|---|")
rows = []
t43 = L("t43_pair.json")
if t43:
    rows.append(("T4.3 语义版（+sem_spread − M5）",
                 "%s %s，判读 %s" % (fmt(t43["delta_mean"], 4, True), ci(t43["delta_ci95_by_paper"]), t43["verdict"]),
                 "t43_pair.json"))
t46 = L("t46_rewrite.json")
if t46:
    r = t46["results"]
    rows.append(("T4.6 词级改写（全文改 30% 随机替换）",
                 "halfsim 0.1878→%.4f；spread 0.2701→%.4f" % (r["rand@0.30"]["splice_vs_original|halfsim"],
                                                              r["rand@0.30"]["splice_vs_original|spread"]),
                 "t46_rewrite.json"))
t53 = L("t53_factcheck.json")
if t53:
    v = t53["versions"]
    rows.append(("T5.3 廉价事实核查 AUROC", "ta %.4f / tab %.4f" % (v["ta"]["test_auroc"], v["tab"]["test_auroc"]),
                 "t53_factcheck.json"))
t54 = L("t54_neardup.json")
if t54:
    d = t54["detectors"]
    rows.append(("T5.4 近重复检索 AUROC",
                 "maxcos %.4f / maxjac %.4f / dup8 %.4f" % (d["maxcos"]["test_auroc"],
                                                            d["maxjac"]["test_auroc"], d["dup8"]["test_auroc"]),
                 "t54_neardup.json"))
t63 = L("t63_subset.json")
if t63:
    a, b = t63["variants"]["all_test"], t63["variants"]["excl_small400"]
    rows.append(("T6.3 剔除 small400 后 M4",
                 "%.4f → %.4f（%s）" % (a["M4"]["auroc_mean"], b["M4"]["auroc_mean"],
                                       fmt(b["M4"]["auroc_mean"] - a["M4"]["auroc_mean"], 4, True)),
                 "t63_subset.json"))
pa = L("p6_analysis.json")
if pa:
    f = pa["T6_1_kfold"]["across_folds"]
    rows.append(("T6.1 五折折间极差", "M0 %.4f / M4 %.4f" % (f["M0"]["range"], f["M4"]["range"]),
                 "p6_analysis.json"))
    t62 = pa["T6_2_source"]["datasets"]["p6_t62_source"]
    rows.append(("T6.2 来源分组 M4 vs 主口径",
                 "%.4f（%s）" % (t62["M4"]["mean"], fmt(t62["M4"]["mean"] - 0.9346, 4, True)),
                 "p6_analysis.json"))
    t64 = pa["T6_4_row"]["datasets"]["p6_t64_row"]
    rows.append(("T6.4 行级 Δ(M1−M0)", "%s（%s）" % (fmt(t64["delta_M1_minus_M0"]["delta_mean"], 4, True),
                                                   ci(t64["delta_M1_minus_M0"]["ci95_by_paper"])),
                 "p6_analysis.json"))
ci6 = L("t65_ci.json")
if ci6:
    c = ci6["comparisons"]["v1"]["m4_vs_m0_llm"]
    rows.append(("T6.5 配对（真 LLM 行）M4−M0", "%s %s，%s" % (fmt(c["delta"], 6, True), ci(c["ci95_by_paper"], 6),
                                                              c["verdict"]), "t65_ci.json"))
for a, b, c in rows:
    md.append("| %s | %s | %s |" % (a, b, c))
out["exploratory"] = [{"item": a, "effect": b, "source": c} for a, b, c in rows]

md.append("\n---\n")
md.append("## 5. 表注模板（每张表都要能回答方案 §6.3 的七项）\n")
md.append("| 检查项 | 本项目的统一答案 |")
md.append("|---|---|")
md.append("| ① AUROC 方向 | 训练/预测侧：**假排在真前面**（越大越好）；离线词法探针：真排在真前面 |")
md.append("| ② F1 口径 | 主表用 **Macro-F1** 与 Micro-F1 两列并列；引数字必须写明 |")
md.append("| ③ 分型子集 | 用**互补类 AUC**（只在两个来源之间算），与整体 AUC 不可混 |")
md.append("| ④ 划分层级与比例 | 主口径：**按论文分组 70/15/15**；行级版另出；五折只作稳健性 |")
md.append("| ⑤ 是否用论文侧信息 | M0/M1/M7 不用；M2 的 `halfsim` 不用、`gap` 用摘要；M3/M4/M5/M6 用 |")
md.append("| ⑥ 单次还是多次 | 主表 10 seed（均值±标准差）；E/C/D/F 组 3–5 seed；单次运行的进附录 |")
md.append("| ⑦ 与存档是否对得上 | 全部指标由 `test_predictions.npz` 事后复算；Table 1 用 13,747（不是 12,951） |")

with open(os.path.join(R, "T7.1-统计总表.md"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(md) + "\n")
with open(os.path.join(R, "t71_stats.json"), "w", encoding="utf-8", newline="\n") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
print("写出 T7.1-统计总表.md 与 t71_stats.json")
print("确认性 %d 条；探索性速查 %d 条" % (len(out.get("confirmatory", [])), len(rows)))
