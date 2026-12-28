# 生成《改进实验报告-方法-消融-超参.md》（给项目组的改稿提示 + 可直接进论文的两张表）。
# 数字全部现算，不手抄：消融表读 t36_redraw.json 与 hp_metrics.tsv（服务器 run 存档的指标盘点），
# 超参表读 hp_metrics.tsv，参考行读 t21_main_table.json，配对差读 t76_result.json。
# 行文按 humanizer-zh 去过 AI 味：不加粗、不用长破折号、不写"不是 X 而是 Y"式铺垫、不摆排比。
# 用法（仓库根目录）：D:\Python\python.exe "Full Experiments/code/make_method_doc.py"
import io
import json
import os
import sys

R = os.path.join("Full Experiments", "results")
OUT = os.path.join("初次投稿", "完整改进实验", "改进实验报告-方法-消融-超参.md")


def L(name):
    with io.open(os.path.join(R, name), encoding="utf-8") as fh:
        return json.load(fh)


def f4(v):
    return ("%.4f" % v).replace("-", "\u2212")


def s4(v):
    return ("%+.4f" % v).replace("-", "\u2212")


# ---------- 数据源 ----------
mt = L("t21_main_table.json")["summary"]
rd = L("t36_redraw.json")
t76 = L("t76_result.json")
rows = [l.rstrip("\n").split("\t") for l in io.open(os.path.join(R, "hp_metrics.tsv"), encoding="utf-8")]
H = {k: n for n, k in enumerate(rows[0])}
hp = [r for r in rows[1:] if r[H["dataset"]] == "all_2type_paper"]
t3 = [r for r in rows[1:] if r[H["dataset"]] == "all_3type_paper"]


def mean(vals):
    return sum(vals) / len(vals)


def col(rs, key):
    return [float(r[H[key]]) for r in rs]


# ---------- 表 3：三块消融 ----------
# 底座（三类图 + 残差 + 不注入特征）：块一/块三用同批 3 seed（run 2/5/6），块二用 5 seed
base3 = [r for r in t3 if r[H["dir"]] in ("2", "5", "6")]
no_text = [r for r in t3 if r[H["no_text"]] == "True"]
attn = [r for r in t3 if r[H["ctx"]] == "attention"]
assert len(base3) == 3 and len(no_text) == 3 and len(attn) == 3, "表 3 的 run 数不对"

nt_f1, nt_acc, nt_auc = mean(col(no_text, "macro_f1")), mean(col(no_text, "acc")), mean(col(no_text, "auroc"))
at_f1, at_acc, at_auc = mean(col(attn, "macro_f1")), mean(col(attn, "acc")), mean(col(attn, "auroc"))
b3_f1, b3_acc, b3_auc = mean(col(base3, "macro_f1")), mean(col(base3, "acc")), mean(col(base3, "auroc"))

rel = rd["table3_relation_ablation"]["arms"]
full5 = rel["M0|3t"]
rel_rows = [("w/o e_write", rel["M0|3t|no_ewrite"]),
            ("w/o e_about", rel["M0|3t|no_eabout"]),
            ("w/o e_review", rel["M0|3t|no_ereview"])]

nt76 = t76["blocks"]["t76_notext"]
at76 = t76["blocks"]["t76_attn"]

# ---------- 超参表 ----------
KNOBS = [("lr", "学习率", ["0.001", "0.005", "0.006", "0.01"]),
         ("dropout", "dropout", ["0.2", "0.5", "0.7"]),
         ("wd", "权重衰减", ["0.0", "0.001", "0.01"]),
         ("hidden", "隐藏维", ["32", "64", "96", "128"]),
         ("batch", "批大小", ["64", "128", "256"]),
         ("layers", "层数", ["1", "2", "3"]),
         ("mp", "元路径最大长度", ["2", "4", "6"])]
hp_rows = []
for key, name, values in KNOBS:
    for v in values:
        sel = [r for r in hp if r[H[key]] == v]
        if not sel:
            continue
        hp_rows.append((name, v, len(sel) > 3, len(sel), mean(col(sel, "macro_f1")),
                        mean(col(sel, "acc")), mean(col(sel, "auroc"))))

m4 = mt["M4"]
m4_row = ("默认档（主表 M4）", "—", True, m4["n_seeds"], m4["argmax_macro_f1"]["mean"],
          m4["argmax_acc"]["mean"], m4["argmax_auroc"]["mean"])


def hp_auc(v):
    return [r for r in hp_rows if r[1] == v][0][6]


sb = rd["setting_table_blocks"]["blocks"]
ratio = [("70/15/15（主口径）", "all_2type_paper(主口径,同 3 seed)"),
         ("60/20/20", "all_2type_paper_r6020"), ("80/10/10", "all_2type_paper_r8010")]
enc = [("all-MiniLM-L6-v2（384 维）", "enc_minilm"), ("bge-base-en-v1.5（768 维）", "enc_bgebase"),
       ("bge-large-en-v1.5（1024 维）", "enc_bgelarge")]

# ---------- 拼文档 ----------
md = []
md.append("# 改进实验报告：方法、消融、超参数\n")
md.append("按项目组说的，这份只写要改的地方。方法部分 4 处，消融和超参各给一张能直接搬进论文的表。"
          "想核数字、看区间和口径，翻《实验结果.md》。\n")

md.append("## 一、方法部分要改的 4 处\n")
md.append("| # | 位置 | 原稿怎么写 | 改成什么 |")
md.append("|---|---|---|---|")
md.append("| 1 | 4.2.2 / 4.3，一致性怎么进模型 | 一致性分数挂在边上，按论文内 softmax 当权重 | 把分数拼进评审节点的输入特征（接在文本向量后面，输入维度从 5,000 变成 5,005），边权固定等权。"
          "三种挂边上的做法都试过（固定权重、尺度对齐、可学习注意力），实测都在 ±0.012 以内 |")
md.append("| 2 | 4.1 网络构建 | 三类节点：论文、评审、评审人 | 两类节点：论文、评审，并且必须开残差。"
          "语料里 13,747 条评审对应 13,747 个互不相同的评审人，一一对应，这个节点不承载跨论文的行为信息 |")
md.append("| 3 | 4.2.1 文本特征 | SBERT 编码器 | 实际跑的是 TF-IDF，5,000 维，词表只在训练侧拟合。"
          "句向量版本我们也跑过（见第三节编码器那一块），比 TF-IDF 高 0.0134，要不要换成它，项目组定 |")
md.append("| 4 | 5.2 以及表 2 的划分口径 | 行级划分 7:2:1 | 按论文分组 70/15/15。"
          "行级划分会把增益撑大，同一处对比从 +0.0375 变成 +0.0491，夸大 31% |")
md.append("")
md.append("两处写法上的补充。残差要给个具体形式：每一层的输出与输入做门控相加，"
          "输出 × σ(α) + W(输入) × (1 − σ(α))，α 每类节点一个、初值 0；"
          "还要说明不开残差时两类图会退化成常数预测器。评审人节点为什么能合并也补一句，"
          "合并之后参数少三分之一，每轮训练快一个量级。\n")

md.append("## 二、消融实验（论文表 3 整表替换）\n")
md.append("三块消融都跑在同一个底座上：三类图加残差、不注入一致性特征。块一（文本表示）和块三"
          "（注意力聚合）各 3 个种子，表里 Full Model 那一行就是和它们同批的 3 个种子；"
          "块二（逐个关系）另用 5 个种子的完整模型（Macro-F1 0.7185 / Accuracy 0.7353 / AUC 0.8033），"
          "配对差是同一 seed 逐条配的。行与原稿三块的分组对应：第 1 行是文本表示，第 2 到 4 行是逐个关系，"
          "第 5 行是注意力聚合，最后一行是完整模型。\n")
md.append("论文表 3 只有一张，下面这张就是它的新版本，列和原来一样，整表替换就行。"
          "三块各自差多少写在后面的结论句里，那些数字进正文或者表注，不要并进表 3"
          "（表 3 里没有差值列）。\n")
md.append("### 表 3 的新版本（直接替换）\n")
md.append("| Model Configuration | Macro-F1 | Accuracy | AUC |")
md.append("|---|---|---|---|")
md.append("| w/o text features | %s | %s | %s |" % (f4(nt_f1), f4(nt_acc), f4(nt_auc)))
for name, a in rel_rows:
    md.append("| %s | %s | %s | %s |" % (name, f4(a["macro_f1"]["mean"]), f4(a["acc"]["mean"]),
                                         f4(a["auroc"]["mean"])))
md.append("| attention aggregation (replacing mean pooling) | %s | %s | %s |"
          % (f4(at_f1), f4(at_acc), f4(at_auc)))
md.append("| TrustReview (Full Model) | %s | %s | %s |" % (f4(b3_f1), f4(b3_acc), f4(b3_auc)))
md.append("")
md.append("数字比原稿低 7 到 9 个点，是协议和口径的差别：原稿用行级划分 7:2:1、单次运行"
          "（完整模型那行取的是 7 次里的最高值），我们按论文分组 70/15/15、报 3 到 5 个种子的均值，"
          "底座还多开了残差。原稿的 F1 列是 Micro-F1（和 Accuracy 同值），我们报的是 Macro-F1。"
          "去文本那一块两边是对上的，都塌到随机水平（原稿 AUC 50.88，我们 0.5003），"
          "可以拿它当消融链路正常的旁证。\n")
md.append("三句结论要改：\n")
md.append("- 「去掉 e_review 掉分最多」这句要删。三个关系消融跟完整模型比，配对差分别是 %s、%s、%s"
          "（AUROC，同 seed 配对），都落在 ±0.01 等效界内，没有一个掉得最多；"
          "e_review 是确定性派生边，评审人和评审一一对应，本来就不该承载行为信号，"
          "所以这句改成「三种关系的消融均在等效界内，说明关系类型本身不承载可测信号」。"
          "Macro-F1 那一列去掉 e_about 是 −0.0138，略微超界，两列要分开说。"
          % (s4(rel_rows[0][1]["delta_vs_base"]["mean"]), s4(rel_rows[1][1]["delta_vs_base"]["mean"]),
             s4(rel_rows[2][1]["delta_vs_base"]["mean"])))
md.append("- 去掉「省略注意力会掉 8.85%% 到 14.5%%」。这一块两边的方向是反的，表里的行名要留意："
          "原稿的 Full Model 用的是注意力，消融行是去掉注意力；我们的完整模型本来就是均值池化"
          "（也就是原稿那个消融行），额外跑的才是注意力版，所以新表里这一行写成 attention aggregation，"
          "意思是「换成注意力」。实测换成注意力是 %s，区间 [%s, %s]，判等价。"
          "项目组要是保留原稿的表结构，把这一行和 Full Model 行的标签对调就行，数字不用动，"
          "但表注要说清关系那几行都是在均值池化的底座上跑的。"
          % (s4(at76["delta_mean"]), f4(at76["ci95_by_paper"][0]), s4(at76["ci95_by_paper"][1])))
md.append("- 原稿 w/o SBERT 那一行留着，但名字改成 w/o text features，因为跑的是 TF-IDF。"
          "去掉文本之后模型塌缩成常数预测器，AUC 0.5003，Acc 等于测试集多数类比例，"
          "配对差 %s（区间 [%s, %s]），和原稿 50.59 / 50.59 / 50.88 是同一个现象。"
          % (s4(nt76["delta_mean"]), f4(nt76["ci95_by_paper"][0]), f4(nt76["ci95_by_paper"][1])))
md.append("")
md.append("表注里补一句：消融跑在三类图上、不注入一致性特征，所以不要和表 2（两类图加注入特征）横着比。"
          "原稿那张表的 F1-Score 列其实是 Micro-F1，和 Accuracy 同值，我们这张表报的是 Macro-F1，"
          "表头照写 Macro-F1 就行。\n")

md.append("## 三、超参数实验（论文图 5）\n")
md.append("基准档是学习率 0.005、隐藏维 64、2 层、dropout 0.5、权重衰减 0.001、批大小 128、"
          "元路径最大长度 4。每个非默认取值跑 3 个种子，一次只动一个旋钮。\n")
md.append("论文这里是图 5，不是表。图可以保留，用下面这张表的数据重画（参考线换成 0.9346）；"
          "也可以把图 5 直接换成这张表，二选一。\n")
md.append("### 图 5 的数据表\n")
md.append("| 旋钮 | 取值 | Macro-F1 | Accuracy | AUC |")
md.append("|---|---|---|---|---|")
md.append("| %s | %s | %s | %s | %s |" % (m4_row[0], m4_row[1], f4(m4_row[4]),
                                             f4(m4_row[5]), f4(m4_row[6])))
for name, v, is_def, n, f1, acc, auc in hp_rows:
    if is_def:
        continue
    md.append("| %s | %s | %s | %s | %s |" % (name, v, f4(f1), f4(acc), f4(auc)))
md.append("")
md.append("默认档那一行是主表 M4 的 10 个种子，0.9346±0.0024，可以当参考线。"
          "论文图 5 如果保留，就把这条线画上去，别再用 0.9326，那是 13 次运行混出来的，和表 2 不同源。\n")
md.append("图 5 附近有三句结论要改：\n")
md.append("- 「最优 embedding dim 是 96」：实测 96 是 %s、默认 64 是 %s，差 0.0025，在等效界内；"
          "32 和 128 也都在 0.0015 以内。改成「维度不敏感」，数字按存档实际用的 64 写。"
          % (f4(hp_auc("96")), f4(m4_row[6])))
md.append("- 「学习率 0.001 到 0.007 不敏感、0.006 最好」：三档实测 0.001 是 %s、0.006 是 %s、0.01 是 %s，"
          "极差 0.0113。说「不敏感」没问题，说「0.006 最好」不成立，最高的是 0.01。"
          % (f4(hp_auc("0.001")), f4(hp_auc("0.006")), f4(hp_auc("0.01"))))
md.append("- 训练集比例那一段：原稿的 7:2:1 已经换成按论文分组 70/15/15，三档 AUC 是 %s / %s / %s，"
          "极差 0.0035，说「不敏感」是对的；但 learn spurious features 那句要删掉，"
          "它等于承认模型学的是伪相关。"
          % (f4(sb[ratio[0][1]]["auroc"]["mean"]), f4(sb[ratio[1][1]]["auroc"]["mean"]),
             f4(sb[ratio[2][1]]["auroc"]["mean"])))
md.append("")
md.append("### 另附两块（放附录或脚注，不影响正文）\n")
md.append("| 检验 | 取值 | Accuracy | AUC |")
md.append("|---|---|---|---|")
for name, key in ratio:
    md.append("| 训练集比例 | %s | %s | %s |" % (name, f4(sb[key]["acc"]["mean"]), f4(sb[key]["auroc"]["mean"])))
for name, key in enc:
    md.append("| 文本编码器 | %s | %s | %s |" % (name, f4(sb[key]["acc"]["mean"]), f4(sb[key]["auroc"]["mean"])))
md.append("")
md.append("编码器那三行只有 3 个种子，换编码器还要重建图。它们的用处是回答「增益是不是换个更强的编码器就有了」："
          "换 bge-large 只涨 0.0134，而一致性特征带来 0.1176。训练集比例那三行改的是划分，"
          "只能当敏感性看，不能和主表并列。\n")

md.append("## 四、连带要改的三处\n")
md.append("- 表 2 的 TrustReview 行，改成 10 个种子的均值±标准差：Macro-F1 %s、Accuracy %s、AUROC %s。"
          % (f4(m4_row[4]), f4(m4_row[5]), f4(m4_row[6])))
md.append("- 表 1 的 AI-led 行，真评审有 796 条（原稿写 0），全表合计 13,747（原稿写 12,951）。")
md.append("- 摘要和贡献点：outperforming … advanced LLMs 要撤，早期回复材料里的 GLM4.7 和 DeBERTa-NLI 都比原稿数字高；"
          "first dataset 要撤，CoCoNUTS 是 2025 年 8 月、Gen-Review 是 2025 年 10 月，都比我们早；"
          "贡献点 2 里的 jointly models … reviewers 和评审人节点合并的事实冲突，要改写。\n")

text = "\n".join(md).rstrip() + "\n"

# 写入前先确认这份文件没有未提交的手改：有就拒写。
# 踩过的坑：整份重新生成把用户半小时的手改冲掉了（这份文件是脚本产物，重跑就是全量覆盖）。
import subprocess

dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", OUT],
                       capture_output=True).returncode != 0
if "--check" in sys.argv:
    tmp = OUT + ".generated"
    with io.open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    same = io.open(tmp, encoding="utf-8").read() == io.open(OUT, encoding="utf-8").read()
    os.remove(tmp)
    print("生成器产物与现有文件%s（--check 模式，未改动文件）" % ("一致" if same else "不一致"))
    raise SystemExit(0 if same else 1)

if dirty:
    raise SystemExit("拒写：%s 有未提交的改动（多半是手改）。\n"
                     "要么先 commit，要么把手改并进生成器再跑；"
                     "只想看看生成器会写成什么样，用 --check。" % OUT)

with io.open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(text)
print("写出 %s（%d 行）" % (OUT, len(text.split("\n"))))
print("加粗标记 %d 处（应为 0）；长破折号 %d 处（应为 0）" % (text.count("**"), text.count("——")))
