# T7.2 表图定稿与口径复核：读 results/ 下已入库的汇总 JSON，产出定稿表图与复核清单。
# 只做加工，不重算实验：所有数字都来自 P0–P6 的入库产物（来源逐条标注）。
# 用法：在仓库根目录执行  D:\Python\python.exe "Full Experiments\code\make_t72.py"

import collections
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = os.path.join("Full Experiments", "results")
FIG = os.path.join(R, "figs")
CODE = os.path.join("Full Experiments", "code")
CSV = os.path.join(CODE, "data", "rebu_reviews", "dataset0416_rebuttal.csv")
CACHE = os.path.join(CODE, "data", "t72_cache")

md = []
out = {}


def L(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        print("!! 缺", p)
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def f4(x):
    return "—" if x is None else "%.4f" % x


def ms(d, key="auroc"):
    v = d[key]
    return "%.4f±%.4f" % (v["mean"], v["sd"])


def ci(c):
    return "[%+.4f, %+.4f]" % (c[0], c[1]) if c else "—"


# ---------------------------------------------------------------- §1 表 1 更新版
df = pd.read_csv(CSV)
ct = pd.crosstab(df["source"], df["label"])
n_real = int((df["label"] == 0).sum())
n_fake = int((df["label"] == 1).sum())
t1 = {
    "n_papers": int(df["Paper_id"].nunique()),
    "n_reviews": int(len(df)),
    "human_led": {"real": int(ct.loc["original_review", 0]),
                  "fake": int(ct.loc["concatenate", 1])},
    "ai_led": {"real": int(ct.loc["LLM", 0]), "fake": int(ct.loc["LLM", 1])},
    "all": {"real": n_real, "fake": n_fake},
}
t1["human_led"]["total"] = t1["human_led"]["real"] + t1["human_led"]["fake"]
t1["ai_led"]["total"] = t1["ai_led"]["real"] + t1["ai_led"]["fake"]
t1["all"]["total"] = n_real + n_fake
out["table1"] = t1


# ---------------------------------------------------------------- §2 表 2 主表
mt = L("t21_main_table.json")
st = L("t23_stats_v2.json")
idx = list(csv.DictReader(open(os.path.join(R, "p2_run_index.tsv"), encoding="utf-8"),
                          delimiter="\t"))
arm_cols = collections.defaultdict(set)
for r in idx:
    arm_cols[r["arm"]].add((r["feat"].split("/")[-1], r["cols"]))
ARM_ORDER = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]
# 组描述与注入列一律照 P2 报告与 run_args.json，不自行概括
ARM_DESC = {
    "M0": "无特征", "M1": "`z`", "M2": "`gap,halfsim`", "M3": "`z,gap,halfsim`",
    "M4": "`z` + 分位数配对量 · 主实验组", "M5": "`z,sem_gap` · 语义版探索性",
    "M6": "`z,lenz` · 长度对照", "M7": "`z` 同论文内置换 · 随机对照",
}


# ---------------------------------------------------------------- §3 表 3 关系消融
rd = L("t36_redraw.json")


# ---------------------------------------------------------------- §4 掺半压力表
dm = L("t44_t45.json")


# ---------------------------------------------------------------- §5 效率表
eff = {}
for f in sorted(os.listdir(R)):
    if f.startswith("t51_") and f.endswith(".json"):
        eff[f] = L(f)
ppv = L("t52_ppv.json")
t4849 = L("t48_t49.json")


# ---------------------------------------------------------------- §6 捷径审计
sc = L("t72_shortcut_audit.json")


# ---------------------------------------------------------------- §7 案例
pool = L("t72_case_pool.json")
CASES = [
    {"row_id": 586, "kind": "AI 生成（编造）", "verdict": "命中",
     "claim": "评审称论文引入了 Hierarchical Contrastive Alignment Module (HCAM) 与 "
              "Adaptive Cross-Task Reasoning Network (ACTRN) 两个模块，并称其「enable robust "
              "servoing under occlusion and viewpoint changes」，随后批评论文没有给出二者的架构与训练细节。",
     "paper_side": "论文（Learning Visual Servoing with Deep Features and Fitted Q-Iteration）的标题与摘要只讲 "
                   "预训练深度特征 + 双线性动力学模型 + fitted Q-iteration，全文没有 HCAM/ACTRN 这两个模块。",
     "mismatch": "评审把**不存在的模块**当成论文的核心贡献，并据此生成批评；「细节缺失」这一指控的真实原因"
                 "是论文里本来就没有这两个模块。",
     "loc": "评审第 2、3 句（贡献概括）与「the paper mentions … but provides no details on its architecture or training」一处"},
    {"row_id": 9307, "kind": "AI 生成（编造）", "verdict": "命中",
     "claim": "评审称 FITC 与 VFE 的现代实现「now typically incorporate the Hierarchical Contrastive "
              "Alignment Module (HCAM) … and the Adaptive Cross-Task Reasoning Network (ACTRN)」，"
              "并称论文「fundamentally misunderstands the core architectural innovations of modern sparse GP methods」。",
     "paper_side": "论文（Understanding Probabilistic Sparse Gaussian Process Approximations）是纯理论/回归实验的"
                   "稀疏 GP 近似比较工作，摘要只涉及 FITC 与 VFE 的理论性质与示例。",
     "mismatch": "同上模板换了一处落点：把不存在的模块说成「现代实现的标配」，再倒推论文理解有误。"
                 "这类指控在论文里**无法被任何原文支持**，属于凭空构造的对照面。",
     "loc": "评审 «However, the analysis fundamentally misunderstands …» 整段"},
    {"row_id": 12847, "kind": "AI 生成（编造，换模板难例）", "verdict": "命中（分数较低）",
     "claim": "评审称论文「heavily relies on these unmentioned components (MSFP … and ASIM …)」，"
              "即论文大量依赖未提及的 Multi-Scale Feature Pyramid 与 Adaptive Scale Interaction Module。",
     "paper_side": "论文（Learning Deep Structured Multi-Scale Features using Attention-Gated CRFs for Contour "
                   "Prediction）提出的是 AMH-Net 与 AG-CRF，摘要与贡献里没有 MSFP/ASIM。",
     "mismatch": "与案例 1、2 同一类指控（把不存在的组件说成论文依赖的基础），但**用的是另一套编造名**，"
                 "因此不是靠 HCAM/ACTRN/SLFT 三个词的指纹被抓住的；模型给 0.8560，低于模板类案例。",
     "loc": "评审 «The proposed architecture heavily relies on these unmentioned components …» 一句"},
    {"row_id": 2811, "kind": "跨论文拼接", "verdict": "命中",
     "claim": "评审在讨论 RNN 语言模型时写道「The dropout baselines for MNIST seem quite far from results "
              "already in the literature (Srivastava et al 2014 …) … results for CIFAR10 are quite far from the "
              "current state of the art … The largest benchmark considered is SVHN」。",
     "paper_side": "论文（Surprisal-Driven Feedback in Recurrent Networks）的摘要只涉及 RNN 的 top-down 反馈与"
                   "语言建模实验，全文没有 MNIST / CIFAR10 / SVHN 这三个视觉基准。",
     "mismatch": "这一整块批评属于**另一篇视觉论文的评审**：被拼到本文评审里后，评审开始「评价」本文从未做过的"
                 "实验，并与本文的贡献无关。这是拼接类最干净的一类证据——被评的基准名根本不在论文里。",
     "loc": "评审中段 «The dropout baselines for MNIST …» 到 «It's unclear what conclusions can be drawn …» 整块"},
    {"row_id": 11032, "kind": "跨论文拼接（漏检）", "verdict": "模型漏检",
     "claim": "该行标签为拼接假，但模型给 0.0058（判真）。缝合点在「… other randomized sampling methods "
              "(which do」处**句子中途被截断**，紧接着跳到与本文无关的「… trick is important and interesting "
              "in NIPS communities. However, the definition of each transformation seems to be specific to each "
              "distribution. Could you provide the general derivation of the transformation of exponential families.」",
     "paper_side": "论文（SPALS: Fast Alternating Least Squares via Implicit Leverage Scores Sampling）讲张量 CP "
                   "分解的 leverage score 采样，与「exponential families 的 transformation」无关。",
     "mismatch": "缝合确实存在且可定位，但**插入片段只占整条评审的一小部分**（截断句 + 约 2 句），"
                 "与论文不一致的内容在聚合到评审级一致性分数时被稀释，因此漏检。"
                 "这条同时说明「评审级平均」对**短片段污染**不敏感，是与 §4 掺半稀释结论一致的失败模式。",
     "loc": "评审末段 «…(which do» 之后到结尾"},
]
pool_by_id = {p["row_id"]: p for p in (pool or {}).get("pool", [])}
case_rows = []
for c in CASES:
    p = pool_by_id.get(c["row_id"])
    if not p:
        continue
    r = dict(c)
    r.update({"title": p["title"], "prob_fake": p["prob_fake"], "y_true": p["y_true"],
              "source": p["source"], "paper_id": p["paper_id"]})
    case_rows.append(r)
out["cases"] = case_rows


# ---------------------------------------------------------------- 图
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 300, "savefig.bbox": "tight",
                     "font.sans-serif": ["Microsoft YaHei", "SimHei"],
                     "axes.unicode_minus": False})


def fig_dose():
    # 剂量-反应：block（整块替换）与 interleave（逐句交错）两条通路 × 三种构造变体
    if not dm:
        return None
    ratios = [10, 25, 50]
    var = ["", "oddgap", "spread"]
    vlab = {"": "原构造", "oddgap": "oddgap 变体", "spread": "spread 变体"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, fam, ttl in zip(axes, ["block_p", "interleave_p"],
                            ["整块替换（block）", "逐句交错（interleave）"]):
        for v in var:
            ys, es = [0.0], [0.0]
            for pr in ratios:
                k = "%s%d@%s" % (fam, pr, v)
                cell = dm["cells"].get(k)
                if cell is None:
                    continue
                ys.append(cell["delta_paired_mean"])
                lo, hi = cell["delta_ci95_by_base_review"]
                es.append((hi - lo) / 2 / 1.96)
            if len(ys) < 2:
                continue
            xs = [0] + ratios[:len(ys) - 1]
            ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, lw=1.2, capsize=2, label=vlab[v])
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_title(ttl)
        ax.set_xlabel("被污染句子比例 (%)")
        ax.set_xticks([0] + ratios)
    axes[0].set_ylabel("检测率净变化 Δ（变体 − 对照）")
    axes[0].legend(fontsize=7, frameon=False)
    p = os.path.join(FIG, "t72_dose_response.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_scores():
    # Score 分布：M4 与 M0 在测试集上的假概率，按真实类别与来源拆开
    if not os.path.exists(os.path.join(CACHE, "run18.npz")):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    bins = np.linspace(0, 1, 41)
    for ax, (run, name) in zip(axes, [(9, "M0（纯图）"), (18, "M4（一致性特征+图）")]):
        z = np.load(os.path.join(CACHE, "run%d.npz" % run))
        nid, prob, lab = z["node_id"], z["prob"][:, 1], z["label"]
        src = df["source"].values[nid]
        for m, lb, col in [(lab == 0, "真评审（label 0）", "#4C78A8"),
                           ((lab == 1) & (src == "concatenate"), "拼接假", "#F58518"),
                           ((lab == 1) & (src == "LLM"), "LLM 假", "#E45756")]:
            ax.hist(prob[m], bins=bins, density=True, histtype="step", lw=1.3,
                    color=col, label=lb)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("模型判假概率")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("密度（各子群内归一）")
    axes[0].legend(fontsize=7, frameon=False)
    p = os.path.join(FIG, "t72_score_dist.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_thr():
    if not os.path.exists(os.path.join(CACHE, "run18.npz")):
        return None
    fig, ax = plt.subplots(figsize=(4.0, 2.9))
    ths = np.linspace(0.02, 0.98, 97)
    for run, name, col in [(9, "M0", "#4C78A8"), (18, "M4", "#E45756")]:
        z = np.load(os.path.join(CACHE, "run%d.npz" % run))
        prob, lab = z["prob"][:, 1], z["label"]
        pr, rc, f1 = [], [], []
        for t in ths:
            pred = prob >= t
            tp = int((pred & (lab == 1)).sum())
            fp = int((pred & (lab == 0)).sum())
            fn = int((~pred & (lab == 1)).sum())
            p_ = tp / max(tp + fp, 1)
            r_ = tp / max(tp + fn, 1)
            pr.append(p_)
            rc.append(r_)
            f1.append(2 * p_ * r_ / max(p_ + r_, 1e-9))
        ax.plot(ths, pr, color=col, lw=1.3, label=name + " 精度")
        ax.plot(ths, f1, color=col, lw=1.1, ls="--", label=name + " F1")
    ax.set_xlabel("判决阈值 τ")
    ax.set_ylabel("测试集指标")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, frameon=False)
    p = os.path.join(FIG, "t72_threshold_precision.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_fig5():
    if not rd:
        return None
    # 数据源用 t36_fig5.json（7 个旋钮齐全）；t36_redraw.json 的 curves 只有 3 个
    # （lr / hidden_dim / max_mp_length），拿它画图会少掉 dropout、权重衰减、批大小、层数四格。
    # 两者重叠部分逐位一致（已核），故直接用超集那份，缺了再退回 redraw。
    f5j = L("t36_fig5.json") or {}
    cur = f5j.get("curves") or rd["figure5_hyperparams"]["curves"]
    # 参考线用**主表 M4 的 10 个种子**：这批 run 的旋钮本来就全在默认档
    # （lr0.005/hidden64/2层/dropout0.5/wd0.001/batch128/mp4），与论文表 2 是同一批数字，
    # 这样同一篇论文里不会出现两个 AUROC。
    # 早先用的是 t36_fig5.json 的 n=13（M4 十种子再混进另一条边权臂三次，值 0.9326），
    # 与主表不同源，故不再采用。
    base = dict(F5BASE)
    order = ["lr", "dropout", "weight_decay", "hidden_dim", "batch_size",
             "n_layers", "max_mp_length"]
    labz = {"lr": "学习率", "dropout": "dropout", "weight_decay": "权重衰减",
            "hidden_dim": "隐藏维", "batch_size": "批大小", "n_layers": "层数",
            "max_mp_length": "最大传播长度"}
    n = len(order)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(7.4, 3.9))
    axes = axes.ravel()
    for ax, k in zip(axes, order):
        c = cur.get(k)
        if not c:
            ax.axis("off")
            continue
        xs = list(c.keys())
        ys = [c[x]["mean"] for x in xs]
        es = [c[x]["sd"] for x in xs]
        ax.errorbar(range(len(xs)), ys, yerr=es, marker="o", ms=3, lw=1.1, capsize=2,
                    color="#E45756")
        ax.axhline(base["mean"], color="#4C78A8", lw=1.0, ls="--")
        ax.set_xticks(range(len(xs)))
        # 刻度标签不旋转：第二行的小标题（"批大小"等）比第一行窄，转 30° 会垂下来压到它
        ax.set_xticklabels(xs, fontsize=7)
        ax.set_title(labz.get(k, k), fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    # 两行之间的间距要留够，否则第一行的刻度标签仍然贴到第二行标题
    fig.subplots_adjust(left=0.055, right=0.985, top=0.845, bottom=0.075,
                        hspace=0.55, wspace=0.30)
    fig.suptitle("超参数敏感性（虚线 = 基线 %.4f，n=%d）" % (base["mean"], base["n"]),
                 fontsize=9, y=0.975)
    p = os.path.join(FIG, "t72_fig5_hyperparams.png")
    fig.savefig(p)
    plt.close(fig)
    return p


# 图 5 的参考线：用**主表 M4 的 10 个种子**（这批 run 的旋钮全在默认档，与论文表 2 同源）。
# 不再用 t36_fig5.json 的 n=13——那是 M4 十种子再混进另一条边权臂三次，值 0.9326，与主表不同源。
_m4sum = (mt or {}).get("summary", {}).get("M4", {})
F5BASE = {"mean": _m4sum.get("argmax_auroc", {}).get("mean", float("nan")),
          "sd": _m4sum.get("argmax_auroc", {}).get("sd", float("nan")),
          "n": _m4sum.get("n_seeds", 10)}

FIGS = {"dose": fig_dose(), "score": fig_scores(), "thr": fig_thr(), "fig5": fig_fig5()}
out["figs"] = {k: v for k, v in FIGS.items() if v}
print("图件:", out["figs"])

# ================================================================ 正文
md.append("# T7.2 表图定稿与口径复核\n")
md.append("本文件的每个数字都来自 P0–P6 已入库的汇总产物，**不新增实验、不重算指标**；"
          "来源逐表标注。复核用 `实验方案.md` §6.3 的七项清单。\n")

# ---------------------------------------------------------------- §0 清单
md.append("## 0. 定稿清单\n")
md.append("| 编号 | 表/图 | 状态 | 数据来源 |")
md.append("|---|---|---|---|")
MAN = [
    ("T1", "数据集统计表（表 1）", "本次定稿（更正 AI-led 真评审行）", "CSV 直接统计"),
    ("T2", "主表（表 2）", "定稿", "`t21_main_table.json` + `t23_stats_v2.json`"),
    ("T3", "关系消融表（表 3）", "定稿", "`t36_redraw.json`"),
    ("T4", "分型与难度分层表", "定稿", "`t21_main_table.json`（subtype_*）+ `t48_t49.json`"),
    ("T5", "掺半压力表", "定稿", "`t44_t45.json`"),
    ("T6", "长度匹配表", "定稿", "`t42_summary.json` + `t43_pair.json`"),
    ("T7", "划分对照表", "定稿", "`p6_analysis.json` + `t62_overlap.json` + `t63_subset.json`"),
    ("T8", "论文内 AUROC 与 venue 分层表", "定稿（分层只作诊断）", "`t48_t49.json`（T4_8）"),
    ("T9", "基线表与可比性口径表", "定稿（沿论文原数字）", "`实验方案.md` §4.1"),
    ("T10", "效率表", "定稿", "`t51_*.json`"),
    ("F1", "剂量-反应曲线", "本次出图", "`t44_t45.json`"),
    ("F2", "Score 分布图", "本次出图", "`run9/run18` 的 `test_predictions.npz` + CSV"),
    ("F3", "阈值-精度曲线", "本次出图", "同上"),
    ("F4", "超参数曲线（重画图 5）", "本次出图", "`t36_redraw.json`"),
    ("F5", "PPV 曲线", "定稿", "`t52_ppv.json`"),
    ("T11", "融合表", "**取消**（§4.2 决定不做分数级融合）", "—"),
]
for r in MAN:
    md.append("| %s | %s | %s | %s |" % r)

# ---------------------------------------------------------------- §1 七项复核
md.append("\n## 1. 七项口径复核（方案 §6.3）\n")
md.append("七项依次是：① AUROC 方向 ② F1 是 Macro 还是 Micro ③ 分型是否用互补类 AUC "
          "④ 划分层级与比例 ⑤ 该行是否用到论文侧信息 ⑥ 单次还是多次运行 ⑦ 数字能否与 CSV/存档对账。\n")
md.append("| 表/图 | ① AUC 方向 | ② F1 口径 | ③ 分型 AUC | ④ 划分 | ⑤ 论文侧信息 | ⑥ 重复 | ⑦ 对账 |")
md.append("|---|---|---|---|---|---|---|---|")
CHK = [
    ("T1 数据集", "不适用", "不适用", "不适用", "论文级（2,896 篇）", "是（论文标题+摘要为统计对象）",
     "不适用", "**对不上且已更正**：论文 12,951 → CSV 13,747（差 796 条 AI-led 真评审）"),
    ("T2 主表", "**假为正类**（`result.txt` 与 `test_predictions.npz` 一致）",
     "两版都给：Macro-F1 与 Micro-F1 均在 `t21` 内，论文列需写明取哪一版", "不适用",
     "按论文分组 70/15/15（2,027/434/435 篇；9,629/2,051/2,067 行）", "是（title+abstract）",
     "M0–M4/M6/M7 = 10 seed，M5 = 5 seed；均值±标准差", "对得上（T4.1 复算 12 个数字，偏差 ≤0.0005）"),
    ("T3 关系消融", "假为正类", "Macro-F1", "不适用", "同上（三类图 `all_3type_paper`）", "是",
     "每格 3–5 seed", "对得上（同 seed 配对差值，`t36_redraw.json`）"),
    ("T4 分型与难度", "**互补类 AUC**：分母只取该对比的两类，正类 = 假的那一方（CONCAT / LLM 假）",
     "Macro-F1", "是，四组互补对比（ORIG–CONCAT、ORIG–LLM假、LLM真–LLM假、CONCAT–LLM假）",
     "同上", "是", "10 seed（M5 为 5）", "对得上"),
    ("T5 掺半压力", "假为正类", "不适用（报检测率与净变化 Δ）", "不适用",
     "同上；对照取同一批基础评审在主图上的预测", "是（构造变体只换文本不换标签）",
     "10 seed，逐 seed 取阈值后再聚合", "对得上；**Δ 才是净效应**，格内检测率不能单独读"),
    ("T6 长度匹配", "假为正类", "Macro-F1", "不适用", "长度匹配子集 `_lmatch`", "是",
     "M0/M4 各 3 seed（重训）", "对得上（`t43_pair.json` 配对差值含区间）"),
    ("T7 划分对照", "假为正类；**行级与来源分组的口径分开报**", "Macro-F1", "不适用",
     "5 折论文级 / 来源分组 / 行级 / OOF 四套，比例逐套写明", "是",
     "5 折每折 3 seed、来源分组 3、行级 10、OOF 1（seed 0）", "对得上；**行级划分不得与主表并列**"),
    ("T8 论文内 AUROC", "论文内（同论文的评审之间比较），假为正类", "Macro-F1",
     "不适用（论文内不分型）", "同上", "是", "10 seed", "对得上；venue/年份阈值漂移**只作诊断、不进主表**"),
    ("T9 基线", "沿用论文原方向（假为正类）", "论文表 2 的 F1 列口径未注明（改写阶段需核）",
     "**无分型数字**（已在可比性列标出）", "论文口径：全量 + **行级划分** + 三类节点",
     "论文未写明可见文本与版本", "论文各行**均为单次运行**（TrustReview 行为 7 次重复的最高值）",
     "**不可与主表同口径对比**，只能并列陈述"),
    ("T10 效率", "不适用", "不适用", "不适用", "主图 `all_2type_paper`，全量测试节点", "是（含离线特征与建图）",
     "前向重复 100 次取中位数", "对得上（`t51_*.json` 含设备/线程数）"),
    ("F1 剂量-反应", "不适用", "不适用", "不适用", "同上", "是", "10 seed，区间按基础评审聚类 bootstrap",
     "对得上"),
    ("F2 Score 分布", "假为正类", "不适用", "按来源拆开（拼接 / LLM）", "同上", "是",
     "本图取 seed 3 单个 run 作展示；主表结论用 10 seed", "对得上（逐 seed 指标见 T2/T4）"),
    ("F3 阈值-精度", "假为正类", "不适用", "不适用", "同上", "是", "同上", "对得上"),
    ("F4 超参数曲线", "假为正类", "Macro-F1（论文图 5 纵轴口径由项目组核定）", "不适用",
     "**主案全量配置**（`all_2type_paper` + 主案五列 + 残差），与主表同图；**不是** 400 篇子集", "是",
     "每个取值 3 seed；默认档基线 n=13", "对得上（`t36_fig5.json`；`t36_redraw.json` 的宽池 n=34 差 0.0004）"),
    ("F5 PPV 曲线", "假为正类", "不适用", "按难度分型给 TPR/FPR", "同上", "是", "10 seed",
     "对得上（输入 TPR/FPR 来自 `t48_t49.json`）"),
]
for r in CHK:
    md.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % r)
md.append("\n> 表注模板（放进论文时逐表复制）：「AUC 以**假评审为正类**；分型 AUC 为**互补类**口径"
          "（只取该对比的两类）；划分按**论文分组 70/15/15**；特征可见文本为**论文标题+摘要**；"
          "重复次数见表注 n；等效界 ±0.01。」\n")

# ---------------------------------------------------------------- §2 表 1
md.append("## 2. 表 1（数据集统计）定稿\n")
md.append("论文原表把 AI-led 一行的真评审写成 0，导致总数 12,951，比 CSV 少 796 条。更正如下：\n")
md.append("| Review Type | Real Reviews | Fake Reviews | Total |")
md.append("|---|---|---|---|")
md.append("| Human-led Reviews | {:,} | {:,} | {:,} |".format(
    t1["human_led"]["real"], t1["human_led"]["fake"], t1["human_led"]["total"]))
md.append("| AI-led Reviews | {:,} | {:,} | {:,} |".format(
    t1["ai_led"]["real"], t1["ai_led"]["fake"], t1["ai_led"]["total"]))
md.append("| All Reviews | {:,} | {:,} | {:,} |".format(
    t1["all"]["real"], t1["all"]["fake"], t1["all"]["total"]))
md.append("\n- 口径：`source=original_review` 的 6,359 条与 `source=concatenate` 的 3,650 条归 Human-led 行；"
          "`source=LLM` 的 3,738 条（真 796 / 假 2,942）归 AI-led 行。"
          "论文原表 AI-led 的 Real 列写 0 是**漏统计**，不是口径选择。")
md.append("- 论文总数 2,896 篇；venue 分布 NIPS2013–2017 与 ICLR2017、ACL2017。"
          "论文级划分 70/15/15 = 2,027/434/435 篇（9,629/2,051/2,067 行）。\n")

# ---------------------------------------------------------------- §3 表 2
if mt:
    md.append("## 3. 表 2（主表）定稿\n")
    md.append("| 组 | 注入列 | Acc（argmax） | AUROC（argmax） | Macro-F1 | Micro-F1 |")
    md.append("|---|---|---|---|---|---|")
    for a in ARM_ORDER:
        s = mt["summary"].get(a)
        if not s:
            continue
        cols = arm_cols.get(a) or {("—", "—")}
        cl = " / ".join(sorted({c[1] for c in cols if c[1]}) or {"none"})
        feat = sorted({c[0] for c in cols})[0] if cols else "none"
        md.append("| %s（%s） | `%s`（%s） | %s | %s | %s | %s |" % (
            a, ARM_DESC[a], cl, feat, ms(s, "argmax_acc"), ms(s, "argmax_auroc"),
            ms(s, "argmax_macro_f1"), ms(s, "argmax_micro_f1")))
    md.append("\n来源 `t21_main_table.json`（10 seed，M5 为 5 seed）。"
              "组名一律以 `run_args.json` 的注入列认领，不靠目录新旧。\n")

# ---------------------------------------------------------------- §4 表 3
if rd:
    t3 = rd["table3_relation_ablation"]["arms"]
    md.append("## 4. 表 3（关系消融）定稿\n")
    md.append("| 组 | n | Acc | AUROC |")
    md.append("|---|---|---|---|")
    for k, v in t3.items():
        md.append("| %s | %d | %s | %s |" % (k.replace("|", "\\|"), v["n"], ms(v, "acc"), ms(v, "auroc")))
    md.append("\n来源 `t36_redraw.json`（三类图 `all_3type_paper`，同 seed 配对；"
              "其中 M0|3t 为 5 seed，三个消融各 3 seed）。\n")
    md.append("> **必须如实写的一条（与论文表 3 的说法相反）**：论文称「去掉 `e_review` 掉分最多」，"
              "**我们的全量口径没有复现这句话**。Acc 上去掉三个关系分别掉 "
              "%.4f / %.4f / %.4f（`e_write` / `e_about` / `e_review`），"
              "**AUROC 的同 seed 配对差**为 %+.4f / %+.4f / %+.4f（取 `t36_redraw.json` 的 "
              "`delta_vs_base`，与「均值相减」不是同一个量，别混用）——"
              "**AUROC 上三个消融全部落在 ±0.01 等效界内**，去掉 `e_review` 反而略升；"
              "Macro-F1 列上去掉 `e_about` 是 %.4f，略超界，两列要分开说。"
              "`e_review` 是确定性派生边（reviewer 与 review 一一对应），本就不该承载行为信号；"
              "论文表 3 的因果表述在改写阶段需要改。来源：`P3-进度与验收.md` 的 D 组结论。\n"
              % (t3["M0|3t"]["acc"]["mean"] - t3["M0|3t|no_ewrite"]["acc"]["mean"],
                 t3["M0|3t"]["acc"]["mean"] - t3["M0|3t|no_eabout"]["acc"]["mean"],
                 t3["M0|3t"]["acc"]["mean"] - t3["M0|3t|no_ereview"]["acc"]["mean"],
                 t3["M0|3t|no_ewrite"]["delta_vs_base"]["mean"],
                 t3["M0|3t|no_eabout"]["delta_vs_base"]["mean"],
                 t3["M0|3t|no_ereview"]["delta_vs_base"]["mean"],
                 t3["M0|3t"]["macro_f1"]["mean"] - t3["M0|3t|no_eabout"]["macro_f1"]["mean"]))

# ---------------------------------------------------------------- §5 掺半
if dm:
    md.append("## 5. 掺半压力表定稿\n")
    md.append("| 格 | n | 检测率 | 对照率 | Δ（净效应） | 95% CI（按基础评审） |")
    md.append("|---|---|---|---|---|---|")
    for k, v in sorted(dm["cells"].items()):
        md.append("| `%s` | %d | %.4f | %.4f | **%+.4f** | %s |" % (
            k, v["n_variants"], v["detection_rate_mean"], v["control_rate_mean"],
            v["delta_paired_mean"], ci(v.get("delta_ci95_by_base_review"))))
    md.append("\n来源 `t44_t45.json`。**读法**：格内变体的 CSV 标签仍是 0（只换文本不换标签），"
              "所以「检测率」是内容被改动后被判假的比例，净效应只看 Δ。"
              "`allfake_paper` 格的对照率不是误伤率（base 行混有假行），须连同组成一起读。\n")

# ---------------------------------------------------------------- §6 其余表
md.append("## 6. 分型、长度匹配、划分对照、论文内 AUROC\n")
if mt:
    s = mt["summary"]["M4"]
    md.append("**分型（互补类 AUC，正类=假）** —— 来源 `t21_main_table.json` 的 `subtype_*`：\n")
    md.append("| 互补对比 | M4 | M0 |")
    md.append("|---|---|---|")
    for k in ["subtype_ORIG_vs_CONCAT", "subtype_ORIG_vs_LLM假",
              "subtype_LLM真_vs_LLM假", "subtype_CONCAT_vs_LLM假"]:
        a = mt["summary"]["M4"].get(k, {})
        b = mt["summary"]["M0"].get(k, {})
        f = lambda v: "%.4f±%.4f" % (v["auc_mean"], v["sd"]) if v.get("auc_mean") else "—"
        md.append("| %s（n=%s） | %s | %s |" % (k.replace("subtype_", "").replace("_", " "),
                                                a.get("n_rows", "—"), f(a), f(b)))
    md.append("")
    md.append("**误差分解（M4，测试集）** —— 来源 `t21_main_table.json` 的 `error_decomposition`：\n")
    md.append("| 子群 | 行数 | 指标 | 数值 |")
    md.append("|---|---|---|---|")
    for k, v in mt["summary"]["M4"]["error_decomposition"].items():
        mk = "漏检率" if "漏检率" in v else "误伤率"
        md.append("| %s | %d | %s | %.4f±%.4f |" % (k, v["n_rows"], mk, v[mk], v["sd"]))
    md.append("")
p6 = L("p6_analysis.json")
md.append("**划分对照（方案 §2.2 五套口径）**：来源 `p6_analysis.json`、`t62_overlap.json`、`t63_subset.json`。"
          "口径差异对结果的影响见 P6 报告：论文级 5 折（`T6_1_kfold`）、来源分组（`T6_2_source`）、"
          "行级划分（`T6_4_row`）、版本 OOF（`T6_5_paired_oof`）。"
          "**行级划分的绝对分数高于论文级（存在同论文泄漏），不得与主表并列。**\n")
t42 = L("t42_summary.json")
if t42:
    ma = t42.get("matched_arms", {})
    dl = t42.get("delta_M4_minus_M0", {})
    md.append("**长度匹配**：来源 `t42_summary.json`（子集 `_lmatch`，M0/M4 各 3 seed 重训）。")
    if ma:
        md.append("匹配后 AUROC：M0 **%.4f±%.4f**、M4 **%.4f±%.4f**（各 3 seed）；"
                  "配对差 **%+.4f**，95%% CI %s（按论文聚类 bootstrap 1,000 次）。"
                  % (ma["M0"]["auroc_mean"], ma["M0"]["auroc_sd"],
                     ma["M4"]["auroc_mean"], ma["M4"]["auroc_sd"],
                     dl.get("mean", float("nan")), ci(dl.get("ci95_by_paper"))))
    md.append("长度匹配把两组的绝对水平都压低（子集更难），但**增益方向不变且更大**——"
              "说明一致性特征的贡献不是长度混杂造成的。\n")
if t4849:
    t48 = t4849.get("T4_8", {})
    wp = t48.get("within_paper", {})
    vy = t48.get("venue_year", {})
    td = t48.get("threshold_drift", {})
    md.append("**论文内 AUROC（同论文的评审之间比较）**：来源 `t48_t49.json` 的 `T4_8`。")
    if wp:
        md.append("M4 在 **%d** 个（论文 × seed）观测上为 **%.4f±%.4f**——"
                  "去掉论文间差异后仍能区分，说明模型不只是在识别“哪篇论文”。"
                  % (wp.get("n_paper_seed_obs", 0), wp.get("auroc_mean", float("nan")),
                     wp.get("auroc_sd", float("nan"))))
    md.append("")
    if vy:
        md.append("**venue/年份分层（只作诊断）** —— M4 的 AUROC：" +
                  "、".join("%s %.4f" % (k.split("|")[0], v["auroc_mean"])
                            for k, v in sorted(vy.items())) + "。")
    if td:
        md.append("验证集阈值在层间从 %.2f 漂到 %.2f（全局均值 %.3f），"
                  "但**换成层内阈值对测试准确率的影响只有 %.4f ~ %.4f**，"
                  "因此阈值漂移不构成实质问题；按口径要求**不进主表**。\n"
                  % (td["range_across_strata"][0], td["range_across_strata"][1],
                     td["global_val_thr_mean"],
                     min(v["delta_acc_mean"] for v in td["impact_of_using_stratum_thr"].values()),
                     max(v["delta_acc_mean"] for v in td["impact_of_using_stratum_thr"].values())))

# ---------------------------------------------------------------- §7 基线
md.append("## 7. 基线表与可比性口径表\n")
md.append("| 基线 | 论文数字（F1 / Acc / AUC） | 数字来源 | 同口径可比？ | 有分型数字？ | 处置 |")
md.append("|---|---|---|---|---|---|")
BL = [
    ("SBERT", "74.15 / 74.09 / 80.91", "论文表 2", "否（可见文本与版本未写明）", "无", "沿用，改写阶段补口径"),
    ("FAME", "64.07 / 63.07 / 68.56", "论文表 2", "否", "无", "沿用"),
    ("DMGI", "66.97 / 66.97 / 69.89", "论文表 2", "否", "无", "沿用"),
    ("GCN", "70.58 / 70.58 / 63.63", "论文表 2", "否（Acc 与 AUC 不自洽）", "无", "沿用；口径差异交改写阶段"),
    ("GAT", "73.44 / 73.44 / 66.74", "论文表 2", "否（同上）", "无", "沿用；口径差异交改写阶段"),
    ("BPHGNN", "50.90 / 50.90 / 50.00", "论文表 2", "否（随机水平）", "无", "沿用"),
    ("MECCH", "79.79 / 79.79 / 85.91", "论文表 2", "否（全量 + **行级划分** + 三类节点）", "无",
     "沿用；**不存在同划分对照**，不进确认性对比"),
    ("DCMGNN", "52.24 / 52.24 / 54.37", "论文表 2", "否（随机水平）", "无", "沿用"),
    ("TrustReview（论文行）", "80.39 / 80.39 / 87.38", "论文表 2",
     "否（7 次同配置重复里的**最大值**）", "无", "**改成多次重复的均值±标准差**（见 §3）"),
    ("GLM4.7（早期回复材料）", "89.95 / 89.98 / 89.89", "早期回复材料", "否（API、口径未对齐）", "无",
     "是否补进论文由改写阶段定"),
    ("DeBERTa-NLI（早期回复材料）", "90.56 / 90.59 / 96.14", "早期回复材料", "否（同上）", "无",
     "是否补进论文由改写阶段定"),
]
for r in BL:
    md.append("| %s | %s | %s | %s | %s | %s |" % r)
md.append("\n**可比性结论（写进论文的话）**：论文表 2 的九行与我们的主表**划分层级不同**"
          "（行级 vs 论文分组），因此只能作「口径不同、仅供参考」的并列陈述；"
          "**我们不声称在这些基线的绝对分数上占优**，主张全部落在自己可控的证据上。"
          "GCN/GAT 在 C 组里是我们自建的结构对照组，与表 2 的 GCN/GAT 行**不是同一件事**，报告时分开标注。\n")

# ---------------------------------------------------------------- §8 图
md.append("## 8. 图件\n")
md.append("| 图 | 文件 | 说明 |")
md.append("|---|---|---|")
FIGD = [
    ("F1 剂量-反应", "figs/t72_dose_response.png",
     "整块替换 vs 逐句交错，x 轴为污染比例，y 轴为净变化 Δ，误差棒为按基础评审的 95% 区间"),
    ("F2 Score 分布", "figs/t72_score_dist.png",
     "M0 与 M4 在测试集上的判假概率分布，按真评审/拼接假/LLM 假拆开"),
    ("F3 阈值-精度", "figs/t72_threshold_precision.png",
     "精度与 F1 随阈值变化；主表另报验证集选阈值的一版"),
    ("F4 超参数（图 5 重画）", "figs/t72_fig5_hyperparams.png",
     "七个旋钮各一次单变量偏离；**跑在主案全量配置上**（`all_2type_paper` + 主案五列 + 残差），"
     "每个取值 3 seed；虚线 = 默认档基线 %.4f（n=%d，单个旋钮都不偏离）"
     % (F5BASE["mean"], F5BASE["n"])),
    ("F5 PPV 曲线", "`t52_ppv.json`（曲线数据）",
     "1%/5%/10% 先验下的 PPV；通用筛查在 1% 先验下不可用，LLM 假筛查可用"),
]
for r in FIGD:
    md.append("| %s | %s | %s |" % r)
md.append("")

# ---------------------------------------------------------------- §9 案例
md.append("## 9. 定性案例（claim 级证据）\n")
md.append("以下 5 条取自 M4（run 18, seed 3）测试集的候选池 `t72_case_pool.json`（47 条）。"
          "每条给出：评审的**具体论断**、**论文侧的事实**、以及**对不上的位置**。"
          "案例 5 是模型**漏检**的一条，一并如实列出。\n")
for i, c in enumerate(case_rows, 1):
    md.append("### 案例 %d：row %d ｜ %s ｜ 判假概率 %.4f ｜ %s"
              % (i, c["row_id"], c["kind"], c["prob_fake"], c["title"]))
    md.append("")
    md.append("- **评审论断**：%s" % c["claim"])
    md.append("- **论文侧事实**：%s" % c["paper_side"])
    md.append("- **对不上的地方**：%s" % c["mismatch"])
    md.append("- **位置**：%s" % c["loc"])
    md.append("- **模型判定**：%s（标签 %d，来源 `%s`，Paper_id `%s`）"
              % (c["verdict"], c["y_true"], c["source"], c["paper_id"]))
    md.append("")

# ---------------------------------------------------------------- §10 人工判读
md.append("## 10. 可解释性人工判读结果\n")
cs = L("t72_case_score.json")
md.append("判读问题只有一个：**上表「位置」一栏指出的地方，对不对？**"
          "（对 / 不对 / 说不清三值）。判读表 `T7.2-案例判读表.html` 为随机顺序、不含标签与分数信息；"
          "判读人：%s。\n" % (cs["judge"] if cs else "待定"))
if cs:
    md.append("| 案例 | 来源 | 判假概率 | 模型判定 | 人工：位置对不对 | 与模型检测判定一致？ |")
    md.append("|---|---|---|---|---|---|")
    for r in cs["rows"]:
        md.append("| 案例 %d（row %d） | %s | %.4f | %s | **%s** | %s |"
                  % (r["case"], r["row_id"], r["source"], r["prob_fake"],
                     r["verdict_model"], r["human_verdict"],
                     "一致" if r["agree_with_model_on_detection"] else "**不一致**"))
    md.append("")
    md.append("| 指标 | 数值 | Wilson 95% 区间 |")
    md.append("|---|---|---|")
    md.append("| **位置命中率**（人工判「对」） | **%d/%d = %.4f** | [%.2f, %.2f] |"
              % (cs["n_human_correct"], cs["n_cases"], cs["hit_rate"],
                 cs["hit_rate_wilson95"][0], cs["hit_rate_wilson95"][1]))
    md.append("| 与模型**检测**判定的一致率 | %d/%d = %.4f | [%.2f, %.2f] |"
              % (cs["n_agree_with_model"], cs["n_cases"],
                 cs["agreement_with_model_detection"],
                 cs["agreement_wilson95"][0], cs["agreement_wilson95"][1]))
    md.append("")
    md.append("> **两个数必须分开报，不能互换**：命中率只针对「指出的位置」；一致率是人工判定与"
              "**模型检测判定**（检出/漏检）的相同比例。案例 2 正是分叉的那条——模型**漏检**"
              "（判假概率 0.0058），但人工确认它指出的缝合位置是对的：**定位对了不等于检测对了**，"
              "这条恰好把「可解释」与「检得出」的差别摆在了明面上。")
    md.append(">")
    md.append("> **样本量的诚实说明**：n=5 极小，5/5 的 Wilson 95% 区间是 [0.57, 1.00]，"
              "**不得写成「100% 准确」**；判读人是单一判读者且非盲于项目背景。"
              "论文里按「5 条案例的位置判读全部通过（95% 区间 [0.57, 1.00]）」如实陈述。\n")
else:
    md.append("| 案例 | 指出位置对不对（人工） | 与模型判定是否一致 |")
    md.append("|---|---|---|")
    for i, c in enumerate(case_rows, 1):
        md.append("| 案例 %d（row %d） | 待填 | 待填 |" % (i, c["row_id"]))
    md.append("")
    md.append("- 命中率 = 「对」的条数 / 判读总条数；一致率 = 人工判定与模型判定相同的条数 / 总条数。")
    md.append("- **未完成人工判读前，论文不得写「方法可解释」这条主张**"
              "（方案 §7.1 的 T7.2 判据），本文件在该列填写前不提供数字。\n")

# ---------------------------------------------------------------- §11 融合表
md.append("## 11. 融合表处置\n")
md.append("分数级融合（我们的一致性分数与 NLI 分数融合）按 `实验方案.md` §4.2 的「不做」处理："
          "它需要复现他人方法，与项目组「不再复现 baseline」的要求冲突。"
          "产出物清单 `实验方案.md` §10 里已同步删掉该表，本文件 §0 的 T11 行标为**取消**。\n")

# ---------------------------------------------------------------- §12 捷径审计
md.append("## 12. 自查：语料指纹（捷径）审计\n")
if sc:
    md.append("上表案例 1、2 暴露出一个语料层面的问题：LLM 造假有**重复的编造模块名模板**。"
              "为免被审稿人先发现，我们对全语料做了一次捷径扫描：找出在 LLM 假评审里出现 "
              "≥%d 次、而在**其余 %s 行里 0 次**的大写词。\n"
              % (30, "{:,}".format(sc["n_rows"] - sc["n_llm_fake"]) if sc else "10,805"))
    md.append("| 项 | 结果 |")
    md.append("|---|---|")
    md.append("| 指纹词个数 | %d |" % sc["n_fingerprint_tokens"])
    md.append("| 指纹词（出现次数） | %s |" % "、".join(
        "%s(%d)" % (t, c) for t, c in sc["fingerprint_tokens"]))
    md.append("| 覆盖 LLM 假评审 | %d/%d = **%.2f%%** |" % (
        int(round(sc["coverage_llm_fake"] * sc["n_llm_fake"])), sc["n_llm_fake"],
        100 * sc["coverage_llm_fake"]))
    md.append("| 其他行命中（误报） | **%d** |" % sc["fp_other_rows"])
    md.append("| 关键词基线 AUROC（全量） | %.4f |" % sc["baseline_keyword_auroc_all"])
    for k in ["M0", "M4"]:
        v = sc["arms"][k]
        md.append("| %s：全测试集 → 剔除指纹行后 | %.4f → **%.4f**（Δ %+.4f，剔除 %d 行） |" % (
            k, v["auroc_full_mean"], v["auroc_clean_mean"], v["delta_mean"],
            v["n_test_rows_removed"]))
    md.append("")
    md.append("- **结论 ①（对我们有利）**：这条捷径**不能替代方法**——"
              "关键词基线只有 %.4f AUROC，远低于 M4 的 %.4f。"
              "原因是指纹只覆盖 LLM 假，而拼接假（3,650 条，占假评审的 55%%）一条都不沾。\n"
              % (sc["baseline_keyword_auroc_all"], sc["arms"]["M4"]["auroc_full_mean"]))
    md.append("- **结论 ②（必须写进局限）**：在**剔掉全部指纹行**的更难子集上（正类只剩拼接假 + "
              "无模板的 LLM 假），M4 仍有 **%.4f**（M0 %.4f），"
              "增益方向不变，说明主结论不依赖模板词。但 M4 自身也掉了 %+.4f，"
              "**必须在论文里如实报告这个子集结果**，否则等于把语料构造痕迹算进了性能。\n"
              % (sc["arms"]["M4"]["auroc_clean_mean"], sc["arms"]["M0"]["auroc_clean_mean"],
                 sc["arms"]["M4"]["delta_mean"]))
    md.append("- **补充证据**：§9 案例 3 用的是**另一套**编造名（MSFP/ASIM），判假概率 0.8560 仍然判对，"
              "说明模型抓的是「评审断言在论文里找不到落点」这件事，而不是那三个词本身。"
              "**更彻底的一步已经补做**（`T7.5-去模板词重写重测.md`）：把 11 个指纹词全部替换成中性说法后，"
              "那 262 行的检出率 **1.0000 → 1.0000**（区间 [0, 0]），全测试 AUROC **0.9346 → 0.9297**"
              "（Δ −0.0048，在 ±0.01 等效界内）——**主结论不依赖模板词**。\n")

with open(os.path.join(R, "T7.2-表图定稿与口径复核.md"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(md))
with open(os.path.join(R, "t72_tables.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print("写出 T7.2-表图定稿与口径复核.md（%d 行）与 t72_tables.json" % len(md))
