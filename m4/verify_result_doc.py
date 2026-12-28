# 复核《实验结果.md》的数字是否都与入库产物一致（含新增的 Table 1 与 Figure 5 两块）。
import io
import json
import os

R = "Full Experiments/results"
t = io.open("初次投稿/完整改进实验/实验结果.md", encoding="utf-8").read()
bad = 0


def L(n):
    with io.open(os.path.join(R, n), encoding="utf-8") as fh:
        return json.load(fh)


def chk(name, ok, detail=""):
    global bad
    if not ok:
        bad += 1
    print("%-44s %s %s" % (name, "OK  " if ok else "FAIL", detail))


st = L("t23_stats_v2.json")["comparisons"]
for c in st:
    chk("确认性对比 %s-%s" % (c["a"], c["b"]),
        ("%+.4f" % c["diff_mean"]) in t and ("%+.4f" % c["ci95"][0]) in t
        and ("%+.4f" % c["ci95"][1]) in t,
        "%+.4f [%+.4f, %+.4f]" % (c["diff_mean"], c["ci95"][0], c["ci95"][1]))

f5 = L("t36_fig5.json")
# 图 5 的参考线现在取主表 M4（10 个种子，与论文表 2 同源），不再用 t36_fig5 的 n=13 混合值
_m4a = L("t21_main_table.json")["summary"]["M4"]["argmax_auroc"]
chk("Figure 5 参考线 = 主表 M4 %.4f±%.4f" % (_m4a["mean"], _m4a["sd"]),
    "%.4f" % _m4a["mean"] in t and "%.4f" % _m4a["sd"] in t,
    "产物 %.4f±%.4f；文档里不应再出现 0.9326 作参考线：%s"
    % (_m4a["mean"], _m4a["sd"], "否" if "相对默认档 0.9326" not in t else "是"))
for knob, vals in f5["curves"].items():
    ok = all(("%.4f" % v["mean"]) in t for v in vals.values())
    chk("Figure 5 %s" % knob, ok,
        " | ".join("%s %.4f±%.4f" % (k, v["mean"], v["sd"]) for k, v in vals.items()))

sb = L("t36_redraw.json")["setting_table_blocks"]["blocks"]
chk("编码器块 minilm/bgebase/bgelarge",
    all(("%.4f" % sb[k]["auroc"]["mean"]) in t for k in ["enc_minilm", "enc_bgebase", "enc_bgelarge"]),
    " / ".join("%.4f" % sb[k]["auroc"]["mean"] for k in ["enc_minilm", "enc_bgebase", "enc_bgelarge"]))
chk("训练集比例三档",
    all(("%.4f" % sb[k]["auroc"]["mean"]) in t
        for k in ["all_2type_paper_r6020", "all_2type_paper_r8010", "all_2type_paper(主口径,同 3 seed)"]),
    " / ".join("%.4f" % sb[k]["auroc"]["mean"]
               for k in ["all_2type_paper(主口径,同 3 seed)", "all_2type_paper_r6020",
                         "all_2type_paper_r8010"]))

# Table 1 的数（直接查 CSV）
import pandas as pd
df = pd.read_csv("Full Experiments/code/data/rebu_reviews/dataset0416_rebuttal.csv")
ct = pd.crosstab(df["source"], df["label"])
t1_ok = all(str(x) in t for x in ["6,359", "3,650", "10,009", "796", "2,942", "3,738",
                                 "7,155", "6,592", "13,747", "2,896"])
chk("Table 1 全部九个数与篇数", t1_ok and int(ct.loc["LLM", 0]) == 796
    and int(ct.loc["LLM", 1]) == 2942 and int(ct.loc["concatenate", 1]) == 3650,
    "LLM 真 %d 假 %d / 拼接假 %d" % (ct.loc["LLM", 0], ct.loc["LLM", 1], ct.loc["concatenate", 1]))
chk("划分规模 2,027/434/435 篇 与 9,629/2,051/2,067 行",
    all(x in t for x in ["2,027", "434", "435", "9,629", "2,051", "2,067"]))

# 新跑的消融（T7.6）：块一文本表示已完成，块三注意力还在跑
import os as _os
_t76 = _os.path.join(R, "t76_result.json")
if _os.path.exists(_t76):
    d76 = json.load(io.open(_t76, encoding="utf-8"))
    b = d76["blocks"].get("t76_notext")
    if b:
        chk("T7.6 块一 文本消融 配对差 −0.2996 [−0.3138, −0.2851]",
            "−0.2996" in t and "−0.3138" in t and "−0.2851" in t,
            "%+.4f [%+.4f, %+.4f] %s" % (b["delta_mean"], b["ci95_by_paper"][0],
                                         b["ci95_by_paper"][1], b["verdict_vs_equiv"]))
        chk("T7.6 块一 塌缩数字 0.5201 / 0.5000 / 0.3421",
            all(x in t for x in ["0.5201", "0.5000", "0.3421"]))
    attn = d76["blocks"].get("t76_attn")
    chk("T7.6 块三 注意力聚合 Δ+0.0023 [−0.0039, +0.0081] 等价",
        attn is not None and all(x in t for x in ["+0.0023", "−0.0039", "+0.0081"]),
        ("%+.4f [%+.4f, %+.4f] %s" % (attn["delta_mean"], attn["ci95_by_paper"][0],
                                      attn["ci95_by_paper"][1], attn["verdict_vs_equiv"])
         if attn else "块三缺失"))
    chk("T7.6 块三 逐 seed 变体 AUROC 0.8000 / 0.8038 / 0.8025",
        all(x in t for x in ["0.8000", "0.8038", "0.8025"]))
    chk("T7.6 表 3 三块齐备（7.1/7.2/7.3）",
        all(x in t for x in ["### 7.1 文本表示", "### 7.2 逐个关系", "### 7.3 注意力聚合"]))
    chk("不再有「跑批中」占位", "跑批中" not in t)

    # 7.1 的基准三列（Acc/AUROC/Macro-F1）不在 t76_result.json 里（那份只存了 AUROC），
    # 来源是 run 总表里同一批基准 run（目录 2/5/6，三类图 + 残差 + 不注入特征）。
    _tsv = os.path.join(R, "T7.4-run总表.tsv")
    if os.path.exists(_tsv):
        _rows = [l.rstrip("\r\n").split("\t") for l in io.open(_tsv, encoding="utf-8")]
        _h = {k: n for n, k in enumerate(_rows[0])}
        _base = {r[_h["run"]]: r for r in _rows[1:]
                 if r[_h["dataset"]] == "all_3type_paper" and r[_h["arm_label"]] == "M0|3t"
                 and r[_h["residual"]] == "True"}
        _want = {"2": ("0.7325", "0.7935", "0.7054"), "5": ("0.7339", "0.8056", "0.7193"),
                 "6": ("0.7325", "0.8005", "0.7217")}
        _ok = all(k in _base and _base[k][_h["acc"]][:6] == v[0]
                  and _base[k][_h["auroc"]][:6] == v[1]
                  and _base[k][_h["macro_f1"]][:6] == v[2] for k, v in _want.items())
        chk("T7.6 块一 基准三列（run 总表 2/5/6）", _ok and all(
            x in t for v in _want.values() for x in v),
            " / ".join("%s AUROC %s" % (k, _base[k][_h["auroc"]][:6])
                       for k in sorted(_want) if k in _base))

# 论文表图 ↔ 本文档的导航块（项目组问过「以哪个表为准」，故把它做成可检查的断言）
_m4 = L("t21_main_table.json")["summary"]["M4"]
chk("导航块：论文表 1/表 2/表 3/图 5 各自对应到哪一节",
    all(x in t for x in ["表 1** → 第一节", "表 2 的 TrustReview 行** → 第二节的 M4 行",
                         "表 3** → 第七节", "图 5** → 第六节"])
    and "## 二、主表（对应论文表 2" in t,
    "表 2 行：Macro-F1 %.4f / Acc %.4f / AUROC %.4f"
    % (_m4["argmax_macro_f1"]["mean"], _m4["argmax_acc"]["mean"], _m4["argmax_auroc"]["mean"]))
chk("导航块：两条防混用提醒（第七节↔第二节不可比、第五节只有首行是主表）",
    all(x in t for x in ["两处不要混着用", "第七节跑在三类图上", "第五节只有第一行是主表"]))

# 表格结构（转义竖线 \| 不计入列分隔）
LINES = t.split("\n")
i = 0
tb = badtb = 0
while i < len(LINES):
    if LINES[i].startswith("|"):
        b = []
        j = i
        while j < len(LINES) and LINES[j].startswith("|"):
            b.append(LINES[j])
            j += 1
        tb += 1
        c = {}
        for x in b:
            n = x.replace("\\|", "").count("|")   # 扣掉转义竖线
            c[n] = c.get(n, 0) + 1
        if len(c) > 1:
            badtb += 1
            print("   !! 表格%d 列数不一: %s" % (tb, c))
        i = j
    else:
        i += 1
chk("表格列数一致（共 %d 张）" % tb, badtb == 0, "不一致 %d 张" % badtb)

print("\nFAIL 共 %d 项；行数 %d" % (bad, len(LINES)))
