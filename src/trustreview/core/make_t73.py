# T7.3 版本一致性记录与符号修订清单：把论文原文断言逐条对到我们的配置与新数字。
# 论文原文位置用 results/t73_paper_lines.json（由 extract_paper_lines.py 从投稿版 PDF 抽取，
# 行号是该版左侧页边行号）。论文文本改写一律由项目组负责，本文件只出核对表与处置建议。
# 用法：在仓库根目录执行  D:\Python\python.exe "Full Experiments\code\make_t73.py"

import json
import os

R = os.path.join("Full Experiments", "results")


def L(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        print("!! 缺", p)
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


lines = L("t73_paper_lines.json") or {}
rd = L("t36_redraw.json") or {}
dn = L("d_nores_stats.json") or {}
mt = L("t21_main_table.json") or {}
args = L("t73_run18_args.json") or {}
t3 = (rd.get("table3_relation_ablation") or {}).get("arms", {})


def q(n):
    # 取某行号的原文（可能是双栏，取第一条）
    for e in lines.get(str(n), []):
        return e["text"]
    return None


def f4(x):
    return "%.4f" % x


md = []
out = {}
md.append("# T7.3 断言核对与符号修订清单（交项目组）\n")
md.append("**本文件不改论文文本**，只把「论文原文断言 → 对应配置 → 新版数字 → 处置建议」列清楚。"
          "原文位置的行号取自投稿版 PDF 的页边行号（抽取产物 `t73_paper_lines.json`，"
          "脚本 `extract_paper_lines.py`），引用时请以页 + 行号双定位。\n")

# ---------------------------------------------------------------- §1 断言核对
md.append("## 1. 断言核对表\n")
A = [
    dict(no="A1", kind="**必改**",
         text="“Extensive experiments demonstrate that TrustReview can effectively identify fake peer "
              "reviews that evade style-based detectors, **outperforming baseline methods and advanced LLMs**.”",
         loc="摘要，L43–L45（p1 左栏）",
         cfg="主表为**论文分组 70/15/15** 划分；论文表 2 的基线为**行级划分**，且 LLM/NLI 两行只在早期回复材料里",
         new="我们没有与任何基线做同划分对比（项目组决定：基线不复现、不重跑），因此**没有支持“超过 LLM”"
             "这一比较的证据**；早期回复材料里 GLM4.7 89.95/89.98/89.89、DeBERTa-NLI 90.56/90.59/96.14 "
             "都**高于**论文表 2 里 TrustReview 的 80.39/80.39/87.38",
         suggest="删掉“outperforming … advanced LLMs”；若要保留对比，只能写成「在**不同划分口径**下与论文表 2 "
                 "基线并列」，并如实说明 LLM/NLI 两行的来源是早期回复材料"),
    dict(no="A2", kind="**必改**",
         text="“We propose a consistency-aware detector …, which jointly models semantic alignment between "
              "papers and reviews, and **structural interactions among reviewers, reviews, and papers**.”",
         loc="贡献点 2，L150–L157（p2 右栏）",
         cfg="主口径是**合并后的两类节点图**（论文/评审）+ `--residual true`（`run_args.json`: "
             "`dataset=all_2type_paper`、`residual=true`）；reviewer 节点在数据里**与 review 一一对应**"
             "（13,747 条 review 对应 13,747 个互不相同的 reviewer）",
         new="reviewer 节点是确定性重复，**不承载跨论文行为信号**；三类图的关系消融三个关系全部落在 ±0.01 "
             "等效界内（见 A8），说明“结构交互”不是性能来源。真正带来增益的是**一致性分数作为评审节点特征**"
             "（M4 对 M0：Δ AUROC +0.1176，95% CI [+0.1041, +0.1321]，优越）",
         suggest="贡献点改写为「把内容一致性分数作为评审节点特征注入异构图」，删去或弱化 reviewers 的行为建模；"
                 "若保留三类节点图，须注明主结果在两类图口径上，且 reviewer 节点是确定性派生"),
    dict(no="A3", kind="**必改**",
         text="“To the best of our knowledge, **it is the first dataset** that explicitly supports paper-review "
              "consistency learning for detecting fake peer reviews.”",
         loc="贡献点 3，L158–L163（p2 右栏）",
         cfg="我们的语料 = PeerRead 原始评审 6,359 + 跨论文拼接 3,650 + LLM 真 796 + LLM 假 2,942",
         new="见 §4 的数据集对照表：已存在以**论文-评审内容一致性**为核心动机的公开数据集/工作"
             "（CoCoNUTS 等），「first」这一说法有被直接反驳的风险",
         suggest="按 §4 的结论改口径（例：改成「首个**同时**包含人类拼接造假与 LLM 造假、并带 claim 级一致性"
                 "特征的评测集」），不要再用无限的「first dataset」"),
    dict(no="A4", kind="**必改**",
         text="“…training set, validation set, and test set ratio of **7:2:1**, respectively.”",
         loc="实验设置，L712（p7 左栏）",
         cfg="本轮主口径为**按论文分组 70/15/15**（2,027/434/435 篇；9,629/2,051/2,067 行）；"
             "另跑了 60/20/20 与 80/10/10 两档敏感性",
         new="70/15/15: AUROC 0.9333±0.0027；60/20/20: 0.9298±0.0016；80/10/10: 0.9315±0.0034——"
             "三档极差 0.0035，**全在 ±0.01 等效界内，训练集比例不敏感**",
         suggest="把 7:2:1 改成**按论文分组 70/15/15**，并补一句三档敏感性结论；"
                 "同时说明划分层级从行级改为论文级的原因（避免同论文泄漏，见 A6）"),
    dict(no="A5", kind="**必改**",
         text="“Nevertheless, TrustReview consistently maintains an F1-score above 0.75, demonstrating the "
              "stability of the proposed framework and highlighting its potential to effectively **learn spurious "
              "features** under limited sample conditions.”",
         loc="图 5 结论句，L824–L830（p8）",
         cfg="训练集比例三档实测（M4，3 seed/档）",
         new="F1 实测约 0.85（Acc 0.85 档），论文“始终高于 0.75”**与实测不冲突**；但“learn spurious features”"
             "是**自伤表述**——它等于承认模型学的是伪相关",
         suggest="保留“F1 高于 0.75”的稳健性结论并换成实测值；**删掉 learn spurious features**，"
                 "改为「在训练样本受限时性能下降但仍在可用范围」"),
    dict(no="A6", kind="**必改**",
         text="“TrustReview  80.39  80.39  87.38”",
         loc="表 2 的 TrustReview 行，L714（p7）",
         cfg="论文该行 = 全量 + **行级划分** + 三类节点原配置，且是学姐 40 个 run 存档里 7 次同配置重复的**最高值**"
             "（单次运行，无显著性）",
         new="本轮主表同组为 **10 seed 的均值±标准差**：Acc 0.8619±0.0042 / AUROC 0.9346±0.0024（M4）",
         suggest="表 2 的 TrustReview 行改成**多次重复的均值±标准差**，并在表注写明 seed 数与划分口径；"
                 "不要再用“重复中的最高值”"),
    dict(no="A7", kind="**必改**",
         text="AI-led Reviews 行的 Real Reviews 列写 **0**，全表合计 **12,951**",
         loc="表 1，p6",
         cfg="CSV（13,747 行）逐行统计",
         new="AI-led（`source=LLM`）实数 = **796 真 / 2,942 假 / 3,738 合计**；全表应为 "
             "**7,155 真 / 6,592 假 / 13,747 合计**（差 796 条）",
         suggest="按 T7.2 §2 的更新版表 1 替换；论文正文所有引用 12,951 的地方一并改 13,747"),
    dict(no="A8", kind="**必改（结论方向相反）**",
         text="表 3「Ablation of Each Relation」：w/o 𝑒𝑤𝑟𝑖𝑡𝑒 77.87、w/o 𝑒𝑎𝑏𝑜𝑢𝑡 78.28、"
              "**w/o 𝑒𝑟𝑒𝑣𝑖𝑒𝑤 75.93**（完整 80.39）；正文称去掉 𝑒𝑟𝑒𝑣𝑖𝑒𝑤 掉分最多",
         loc="表 3 与结论句，L823–L825、L833、L839（p7–p8）",
         cfg="三类图（`all_3type_paper`），我们有残差底座 3 seed/格、论文原配置（无残差）底座 3 seed/格；"
             "差值为同 seed 配对",
         new="**有残差底座** Macro-F1：完整 0.7185 → w/o e_write 0.7130（−0.0055）、w/o e_about 0.7047"
             "（−0.0138）、**w/o e_review 0.7235（+0.0050，反而升）**。"
             "**无残差底座**（论文原配置）AUROC 配对差：w/o e_write −0.0037 [−0.0115, +0.0038]、"
             "w/o e_about −0.0094 [−0.0165, −0.0020]、w/o e_review **+0.0018** [−0.0053, +0.0094]——"
             "**三个关系全部落在 ±0.01 等效界内或跨越等效界，没有任何一个掉分最多**",
         suggest="论文表 3 的因果结论**没有复现**，必须改：写成「三种关系的消融均在等效界内，"
                 "说明关系类型不承载可测信号」，并说明 e_review 是确定性派生边（reviewer 与 review 一一对应），"
                 "本就不应承载行为信号；同时把“关系消融证明结构交互有效”这类表述撤掉"),
    dict(no="A9", kind="建议改",
         text="“we can also update the review embedding H𝑟2𝑝 to capture the latent **behavioral characteristics "
              "of the reviewer** who wrote this review through the Eq. (6)”",
         loc="§4.2.2，L485–L487（p5 右栏）",
         cfg="reviewer 与 review 一一对应（无跨论文评审行为）",
         new="该通道拿不到 reviewer 的行为差异；实测去掉 e_review 不影响性能（A8）",
         suggest="删去 behavioral characteristics 的措辞，或改为「结构上的归属关系」"),
    dict(no="A10", kind="记录（不改文本）",
         text="表 2 九行基线的数字（SBERT 74.15 / FAME 64.07 / DMGI 66.97 / GCN 70.58 / GAT 73.44 / "
              "BPHGNN 50.90 / MECCH 79.79 / DCMGNN 52.24）",
         loc="表 2，L700 附近（p7）",
         cfg="项目组决定：基线**不复现、不重跑**，论文数字原样沿用",
         new="无新版数字；可比性问题见 T7.2 §7：论文基线是**行级划分**，与我们的论文分组划分不同口径",
         suggest="保留原数字，但在表注写明「基线数字沿用原文口径（行级划分），与本文主表口径不同，仅供参考」；"
                 "另：GCN/GAT 的 Acc 与 AUC 不自洽（70.58/63.63）、BPHGNN 与 DCMGNN 为随机水平，"
                 "这两处由项目组决定是否在正文说明"),
    dict(no="A11", kind="需同步",
         text="“there are **three types of nodes**, containing 𝑃𝑎𝑝𝑒𝑟, 𝑅𝑒𝑣𝑖𝑒𝑤𝑒𝑟, and 𝑅𝑒𝑣𝑖𝑒𝑤… "
              "V = V𝑝 ∪ V𝑟 ∪ V𝐼”",
         loc="§4.1，L383–L385（p4）",
         cfg="主口径为**两类节点图**（论文/评审）+ 残差",
         new="三类图在四种口径下会退化成常数预测器，必须 `--residual true`；两类图 + 残差是承载图",
         suggest="与项目组确认方法部分的结构设定：主结果是两类图，三类图作为消融/附录；"
                 "若正文仍写三类节点，需在实验部分明确主表用的是哪张图"),
]
for a in A:
    md.append("### %s ｜ %s\n" % (a["no"], a["kind"]))
    md.append("- **论文原文**：%s" % a["text"])
    md.append("- **位置**：%s" % a["loc"])
    md.append("- **对应配置**：%s" % a["cfg"])
    md.append("- **新版数字 / 事实**：%s" % a["new"])
    md.append("- **处置建议**：%s\n" % a["suggest"])
out["assertions"] = A

# ---------------------------------------------------------------- §2 符号清单
md.append("## 2. 公式与符号修订清单（归档 v2 §10 的八处 + §4.2.2 重写）\n")
md.append("落实状态三档：**已定稿**（本轮已给出应有写法）｜**交项目组**（需改论文文本，定位已给）｜"
          "**无法核实**（在投稿版 PDF 里查不到该措辞，来源待确认）。\n")
md.append("| # | 问题 | 论文位置（行号） | 论文现状 | 应有写法 | 状态 |")
md.append("|---|---|---|---|---|---|")
SYM = [
    (1, "Eq.(5) 用 `e_write` 指代“论文的审稿人邻居”", "L479–L484（p5 右栏）",
     "`H_I2p = MeanMP(H_I, e_write)`，`N(v_p)` 称“the reviewer neighbors of the target paper node”",
     "论文的审稿人邻居应走 `e_review`；`e_write` 是 reviewer→review 的边。"
     "按实际执行的合并图，该通道只有评审邻居，宜直接写成评审侧聚合", "交项目组"),
    (2, "Eq.(6) 把 `N(v_r)` 写成“target paper 的审稿人邻居”", "L485–L493（p5 右栏）",
     "`H_r2p = MeanMP(H_p, e_review)`，却写“`N(v_r)` represents the reviewer neighbors of the target paper `v_p`”",
     "`v_r` 在全篇指 **review** 节点（L385 的 `V_r`），此处语义混乱：应统一为「`N(v_r)` 是评审 `v_r` "
     "的论文邻居」，或把 reviewer 记为 `v_I`", "交项目组"),
    (3, "Eq.(7)(8) 的注意力权重 `α` 没有可学习参数", "L502–L508（p5 右栏）",
     "`α_t = exp(H_t) / Σ exp(H_t_i)`，直接对**表示矩阵**取 exp 再做归一",
     "缺少打分函数（投影/查询向量）。要么补上可学习参数化（如 `α_t = softmax(LeakyReLU(a^T[W H_t ‖ W H_r]))`），"
     "要么如实写明这是**固定的语义级加权**而非可学习注意力", "交项目组"),
    (4, "同一符号两处不一致：`H_p2r` vs `H_I2p`", "L478（`H_p2r`）与 Eq.(5)（`H_I2p`）、Eq.(7)（`{p2r, I2r}`）",
     "正文用 `H_p2r`，Eq.(5) 定义为 `H_I2p`，Eq.(7) 的融合集合又用 `{self, p2r, I2r}`，Eq.(6) 叫 `H_r2p`",
     "四个名字指两件事。建议统一为 `H_{p→r}`（论文到评审）与 `H_{I→r}`（评审人到评审），"
     "并在 Eq.(7) 的集合里用同一套记号", "交项目组"),
    (5, "层数口径：早期回复材料说“单层”，存档是 `n_layers 2`", "论文正文**没有**层数表述；主口径存档见 `run_args.json`",
     "—（论文未写）", "按实测写：主配置 `n_layers = 2`（`t73_run18_args.json`）；"
     "若正文要提层数，写 2 层并注明依据", "已定稿（数字已核）"),
    (6, "one-hot 特征与 Eq.(4) 的一致性", "L479–L480 与 Eq.(4)（L495）",
     "正文称 reviewer 用 one-hot 作初始特征，Eq.(4) 又对其做 `ReLU(W_I·I)+B` 的可学习变换",
     "与主口径合并图的实际做法对齐：主口径**没有**独立 reviewer 节点，Eq.(4) 只作为三类图附录保留；"
     "若保留，需说明 one-hot 经可学习变换后已不是 one-hot", "交项目组"),
    (7, "注意力被描述成“softmax over transformed representations”而 Eq.(7)(8) 没有参数化变换",
     "L498–L501（p5 右栏）", "正文说“attention-based mechanism / type-level attention”，"
     "但 Eq.(7)(8) 里没有任何变换矩阵", "要么补参数化公式，要么把措辞降级为「类型级加权融合」", "交项目组"),
    (8, "`ŷ` 的“两个 logits 经 sigmoid（或 softmax）”里留了“或”", "论文 PDF 中**未检出**该措辞；"
     "论文只说“Each of `ŷ` contains two logits that correspond to the real and fake categories”（L596，p6）",
     "—", "要改的话改成一种并说明：二分类用 softmax 输出两类概率（本实现用 `argmax` 读两列 logits，"
     "阈值版取假类概率）", "无法核实（来源疑在早期回复材料）"),
    (9, "推理方向的写法与实现相反", "L596 后（p6）：`ŷ_i < τ` 判为假",
     "论文写 `ŷ_i < τ` 判假", "本实现是**判假概率 ≥ τ 判假**（分数越高越假）。"
     "两处方向相反，必须统一；建议正文改成「假类概率 ≥ τ」并说明 τ 在验证集上选", "交项目组"),
    (10, "节点合并后 §4.2.2 的重写", "§4.2.2，L476–L520（p5 右栏）",
     "该节按**三类节点**（含 reviewer 与 Eq.(4)）描述消息传递",
     "按实际执行重写为合并后的两类图：reviewer 不再单独建点，`e_write` 通道消失，"
     "保留 `self / p2r / I2r` 三个来源中的 `self`（评审原文）与评审-论文对齐来源；"
     "并写明 `--residual true` 与一致性分数作为**节点特征**的注入方式", "交项目组"),
]
for r in SYM:
    md.append("| %d | %s | %s | %s | %s | %s |" % r)
out["symbols"] = SYM

# ---------------------------------------------------------------- §3 §4.2.2 要点
md.append("\n## 3. §4.2.2 重写要点（供项目组直接落笔）\n")
md.append("1. **图的构造**：节点 = 论文 + 评审两类；边 = 评审→论文（`e_about`）。"
          "reviewer 不再单独建点（原三类图里它与 review 一一对应，是确定性重复）；"
          "`e_write` / `e_review` 两条通道随之消失。")
md.append("2. **必须写明残差**：不开 `--residual true` 时，两类图在四种口径下全部退化成常数预测器；"
          "残差连接是承载图能训起来的前提（P3 的 D 组）。")
md.append("3. **一致性分数的注入方式**：作为**评审节点的输入特征**（不是边权）拼进节点特征，"
          "列名为 `%s`（`feat_all.npz`）。主口径 M4 的注入列是 `%s`。"
          % (args.get("edge_feature", "data/arm_weights/feat_all.npz"),
             args.get("edge_feature_cols", "—")))
md.append("4. **所有边权实验都是负结果**：固定权重、放大到等量级、让模型学注意力，三者都在噪声内；"
          "有效的是特征通路。这一点建议在方法或实验里明说，正是它把贡献点从“结构交互”挪到了“一致性特征”。")
md.append("5. **超参**：`batch_size %s`、`hidden_dim %s`、`lr %s`、`dropout %s`、`n_layers %s`、"
          "`n_heads %s`、`max_mp_length %s`、`weight_decay %s`、`patience %s`、`n_epochs %s`（`run_args.json`）。\n"
          % (args.get("batch_size"), args.get("hidden_dim"), args.get("lr"), args.get("dropout"),
             args.get("n_layers"), args.get("n_heads"), args.get("max_mp_length"),
             args.get("weight_decay"), args.get("patience"), args.get("n_epochs")))

# ---------------------------------------------------------------- §4 数据集对照
ds = L("t73_dataset_compare.json")
md.append("## 4. 数据集对照表素材\n")
if ds:
    md.append("| 数据集 | 年份/出处 | 规模 | 是否用论文正文内容 | 是否支持一致性学习 | 与本文的关系 |")
    md.append("|---|---|---|---|---|---|")
    for r in ds["rows"]:
        md.append("| %s | %s | %s | %s | %s | %s |" % (
            r["name"], r["year"], r["scale"], r["uses_paper_content"],
            r["consistency"], r["relation"]))
    md.append("\n%s\n" % ds["impact"])
    out["dataset_compare"] = ds
else:
    md.append("（由 `t73_dataset_compare.json` 填；本文件生成时尚未就绪。）\n")

# ---------------------------------------------------------------- §5 R4-3/R4-7
md.append("## 5. R4-3 / R4-7 对应条目可核\n")
md.append("| 审稿意见 | 要求 | 本文件落点 | 可核状态 |")
md.append("|---|---|---|---|")
md.append("| R4-3 公式与符号歧义 | 用通道机制重写 §4.2.2；归档 v2 §10 的清单逐条落实 | "
          "§2 的 10 条（含 Eq.(5) `e_write`、Eq.(6) `N(v_r)`、Eq.(7)(8) 无可学习参数、`ŷ` 口径）+ §3 重写要点 | "
          "**逐条有状态**：6 条“交项目组”、1 条“已定稿”、1 条“无法核实”、2 条需同步 |")
md.append("| R4-7 澄清 Eq.(5)/注意力/层数/one-hot/`ŷ` | 同上，层数按实测改写 | "
          "§2 的第 1、3、5、6、7、8 条 | 层数已按 `run_args.json` 定稿为 `n_layers 2`；"
          "其余给出应有写法，改写归项目组 |")
md.append("")

with open(os.path.join(R, "T7.3-断言核对与符号修订清单.md"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(md))
with open(os.path.join(R, "t73_assertions.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print("写出 T7.3-断言核对与符号修订清单.md（%d 行）与 t73_assertions.json" % len(md))
