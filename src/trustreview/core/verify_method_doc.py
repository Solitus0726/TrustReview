# 复核《改进实验报告-方法-消融-超参.md》：两张论文表的每个数字都从产物现算再逐行比对。
# 用法（仓库根目录）：D:\Python\python.exe "Full Experiments/code/verify_method_doc.py"
import io
import json
import os
import sys

R = os.path.join("Full Experiments", "results")
DOC = os.path.join("初次投稿", "完整改进实验", "改进实验报告-方法-消融-超参.md")
t = io.open(DOC, encoding="utf-8").read()
bad = 0


def L(name):
    with io.open(os.path.join(R, name), encoding="utf-8") as fh:
        return json.load(fh)


def chk(name, ok, detail=""):
    global bad
    if not ok:
        bad += 1
    print("%-52s %s %s" % (name, "OK  " if ok else "FAIL", detail))


def f4(v):
    return ("%.4f" % v).replace("-", "\u2212")


def s4(v):
    return ("%+.4f" % v).replace("-", "\u2212")


def mean(xs):
    return sum(xs) / len(xs)


rows = [l.rstrip("\n").split("\t") for l in io.open(os.path.join(R, "hp_metrics.tsv"), encoding="utf-8")]
H = {k: n for n, k in enumerate(rows[0])}
hp = [r for r in rows[1:] if r[H["dataset"]] == "all_2type_paper"]
t3 = [r for r in rows[1:] if r[H["dataset"]] == "all_3type_paper"]


def col(rs, key):
    return [float(r[H[key]]) for r in rs]


# ---------- 表 3 ----------
base3 = [r for r in t3 if r[H["dir"]] in ("2", "5", "6")]
no_text = [r for r in t3 if r[H["no_text"]] == "True"]
attn = [r for r in t3 if r[H["ctx"]] == "attention"]
rd = L("t36_redraw.json")["table3_relation_ablation"]["arms"]
t76 = L("t76_result.json")["blocks"]

want = {
    "w/o text features": (mean(col(no_text, "macro_f1")), mean(col(no_text, "acc")), mean(col(no_text, "auroc"))),
    "w/o e_write": (rd["M0|3t|no_ewrite"]["macro_f1"]["mean"], rd["M0|3t|no_ewrite"]["acc"]["mean"],
                    rd["M0|3t|no_ewrite"]["auroc"]["mean"]),
    "w/o e_about": (rd["M0|3t|no_eabout"]["macro_f1"]["mean"], rd["M0|3t|no_eabout"]["acc"]["mean"],
                    rd["M0|3t|no_eabout"]["auroc"]["mean"]),
    "w/o e_review": (rd["M0|3t|no_ereview"]["macro_f1"]["mean"], rd["M0|3t|no_ereview"]["acc"]["mean"],
                     rd["M0|3t|no_ereview"]["auroc"]["mean"]),
    "attention aggregation (replacing mean pooling)":
        (mean(col(attn, "macro_f1")), mean(col(attn, "acc")), mean(col(attn, "auroc"))),
    "TrustReview (Full Model)": (mean(col(base3, "macro_f1")), mean(col(base3, "acc")), mean(col(base3, "auroc"))),
}
for name, (m, a, u) in want.items():
    line = "| %s | %s | %s | %s |" % (name, f4(m), f4(a), f4(u))
    chk("表 3 %s → %s / %s / %s" % (name, f4(m), f4(a), f4(u)), line in t)

# 配对差不再单独列表（项目组那边只放一张表），但数字必须还在正文的结论句里
diffs = {"w/o text features": s4(t76["t76_notext"]["delta_mean"]),
         "w/o e_write": s4(rd["M0|3t|no_ewrite"]["delta_vs_base"]["mean"]),
         "w/o e_about": s4(rd["M0|3t|no_eabout"]["delta_vs_base"]["mean"]),
         "w/o e_review": s4(rd["M0|3t|no_ereview"]["delta_vs_base"]["mean"]),
         "w/o attention aggregation": s4(t76["t76_attn"]["delta_mean"])}
for name, d in diffs.items():
    chk("配对差 %s = %s 写在正文里" % (name, d), d in t)
chk("配对差表已删除（只剩一张论文表）", "| 消融 | 配对差 |" not in t and "95% 区间 | 判读 |" not in t)
chk("注意力那行的区间仍在正文",
    "[%s, %s]" % (f4(t76["t76_attn"]["ci95_by_paper"][0]), s4(t76["t76_attn"]["ci95_by_paper"][1])) in t)
chk("文本消融那行的区间仍在正文",
    "[%s, %s]" % (f4(t76["t76_notext"]["ci95_by_paper"][0]),
                  f4(t76["t76_notext"]["ci95_by_paper"][1])) in t)

# 块二的 5 seed 完整模型（正文里给的那三个数）
full5 = rd["M0|3t"]
chk("块二 5 seed 完整模型 0.7185 / 0.7353 / 0.8033",
    all(x in t for x in [f4(full5["macro_f1"]["mean"]), f4(full5["acc"]["mean"]),
                         f4(full5["auroc"]["mean"])]),
    "%s / %s / %s" % (f4(full5["macro_f1"]["mean"]), f4(full5["acc"]["mean"]), f4(full5["auroc"]["mean"])))

# ---------- 超参表 ----------
KNOBS = [("lr", "学习率", ["0.001", "0.006", "0.01"]),
         ("dropout", "dropout", ["0.2", "0.7"]),
         ("wd", "权重衰减", ["0.0", "0.01"]),
         ("hidden", "隐藏维", ["32", "96", "128"]),
         ("batch", "批大小", ["64", "256"]),
         ("layers", "层数", ["1", "3"]),
         ("mp", "元路径最大长度", ["2", "6"])]
n_cells = 0
for key, name, values in KNOBS:
    for v in values:
        sel = [r for r in hp if r[H[key]] == v]
        line = "| %s | %s | %s | %s | %s |" % (name, v, f4(mean(col(sel, "macro_f1"))),
                                              f4(mean(col(sel, "acc"))), f4(mean(col(sel, "auroc"))))
        n_cells += 1
        chk("超参 %s=%s（n=%d）" % (name, v, len(sel)), line in t,
            "%s / %s / %s" % (f4(mean(col(sel, "macro_f1"))), f4(mean(col(sel, "acc"))),
                              f4(mean(col(sel, "auroc")))))
m4 = L("t21_main_table.json")["summary"]["M4"]
chk("默认档参考行 = 主表 M4（%d seed）" % m4["n_seeds"],
    "| 默认档（主表 M4） | — | %s | %s | %s |"
    % (f4(m4["argmax_macro_f1"]["mean"]), f4(m4["argmax_acc"]["mean"]),
       f4(m4["argmax_auroc"]["mean"])) in t)

# ---------- 附录两块 ----------
sb = L("t36_redraw.json")["setting_table_blocks"]["blocks"]
for name, key in [("70/15/15（主口径）", "all_2type_paper(主口径,同 3 seed)"),
                  ("60/20/20", "all_2type_paper_r6020"), ("80/10/10", "all_2type_paper_r8010")]:
    line = "| 训练集比例 | %s | %s | %s |" % (name, f4(sb[key]["acc"]["mean"]), f4(sb[key]["auroc"]["mean"]))
    chk("训练集比例 %s" % name, line in t)
for name, key in [("all-MiniLM-L6-v2（384 维）", "enc_minilm"), ("bge-base-en-v1.5（768 维）", "enc_bgebase"),
                  ("bge-large-en-v1.5（1024 维）", "enc_bgelarge")]:
    line = "| 文本编码器 | %s | %s | %s |" % (name, f4(sb[key]["acc"]["mean"]), f4(sb[key]["auroc"]["mean"]))
    chk("编码器 %s" % name, line in t)

# 风格与口径（第五节是可引文献，英文条目里的页码区间用半字线是学术惯例，检查时豁免）
_REF = "## 五、这几篇可以直接引"
body = t.split(_REF)[0] if _REF in t else t
chk("正文无仓库路径与内部编号（查证索引除外）",
    not any(x in body for x in ["Full Experiments", "results/", ".json", ".py",
                                "t21_", "t36_", "t76_", "run "]))
chk("无行话「臂」", "臂" not in t)
chk("无破折号（长破折号）", "——" not in t)
chk("无半字线（中文正文里范围统一写成「到」）", "\u2013" not in body,
    "正文出现 %d 处" % body.count("\u2013"))
chk("全文无加粗标记（用户要求去掉所有加粗）", "**" not in t, "出现 %d 处" % t.count("**"))
chk("长破折号只用于表格占位（不超过 4 处）", t.count("\u2014") <= 4, "出现 %d 处" % t.count("\u2014"))
chk("全文无加粗标记（用户要求去掉所有加粗）", "**" not in t, "出现 %d 处" % t.count("**"))
chk("无 AI 味的固定句式（不是…而是…／值得注意的是／综上）",
    not any(x in t for x in ["值得注意的是", "综上所述", "不仅仅是", "而是", "让我们", "深入探讨"]))
chk("写明消融与主表不可横比", "不要和表 2" in t or "不能横比" in t)
chk("超参表写明参考线是主表 M4 的 0.9346",
    "0.9346" in t and "默认档那一行是主表 M4 的 10 个种子" in t)
chk("方法是 4 处、连带是 3 处", "4 处" in t and ("3 处" in t or "三处" in t))
chk("两张表列数一致", t.count("| Model Configuration | Macro-F1 | Accuracy | AUC |") == 1
    and t.count("| 旋钮 | 取值 | Macro-F1 | Accuracy | AUC |") == 1)
chk("第二节有「为什么比原稿低」的简短说明（一段话，不铺表格）",
    "比原稿低 7 到 9 个" in t and "| 差异来源 |" not in t)
chk("说明里覆盖口径差别的要点（划分 / 报数 / F1 口径 / 残差）",
    all(x in t for x in ["行级划分 7:2:1", "按论文分组 70/15/15", "最高值", "Micro-F1", "残差"]))
chk("说明里给出去文本那块两边对上的旁证",
    "原稿 AUC 50.88，我们 0.5003" in t)

print("\nFAIL 共 %d 项；表 3 六行 + 配对差五行 + 超参 %d 格 + 附录 6 行；文档 %d 行"
      % (bad, n_cells, len(t.split("\n"))))
sys.exit(1 if bad else 0)
