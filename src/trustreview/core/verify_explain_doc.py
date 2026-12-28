# 复核《实验讲解.md》里的数字是否与入库产物一致（讲解稿专用）。
# 用法：在仓库根目录执行  D:\Python\python.exe "Full Experiments\code\verify_explain_doc.py"
import io
import json
import os

R = os.path.join("Full Experiments", "results")
DOC = os.path.join("初次投稿", "完整改进实验", "实验讲解.md")
t = io.open(DOC, encoding="utf-8").read()
bad = 0


def L(n):
    with io.open(os.path.join(R, n), encoding="utf-8") as fh:
        return json.load(fh)


def chk(name, ok, detail=""):
    global bad
    if not ok:
        bad += 1
    print("%-46s %s %s" % (name, "OK  " if ok else "FAIL", detail))


def f4(v):
    return ("%.4f" % v).replace("-", "\u2212")


def s4(v):
    return ("%+.4f" % v).replace("-", "\u2212")


# 1. 主表八组：三个指标全查（讲解稿的 §2.5 表只列 AUROC，M4 那行列三个）
mt = L("t21_main_table.json")["summary"]
for arm in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
    s = mt[arm]
    chk("主表 %s AUROC %.4f" % (arm, s["argmax_auroc"]["mean"]),
        f4(s["argmax_auroc"]["mean"]) in t, "n_seeds=%d" % s["n_seeds"])
chk("主表 M4 三列（F1 0.8614 / Acc 0.8619 / AUROC 0.9346）",
    all(f4(mt["M4"][k]["mean"]) in t for k in ["argmax_macro_f1", "argmax_acc", "argmax_auroc"]),
    " / ".join(f4(mt["M4"][k]["mean"]) for k in ["argmax_macro_f1", "argmax_acc", "argmax_auroc"]))

# 主表内的组间差（讲解稿引的是四舍五入到 4 位的差值）
pairs = [("M4", "M0", 0.1176), ("M1", "M0", 0.0375), ("M2", "M0", 0.0913),
         ("M3", "M2", 0.0165), ("M4", "M2", 0.0263), ("M4", "M6", 0.0687)]
for a, b, want in pairs:
    got = mt[a]["argmax_auroc"]["mean"] - mt[b]["argmax_auroc"]["mean"]
    # 文档里差值有时写成"离 M4 差 0.0687"，所以有符号与无符号两种写法都接受
    chk("差值 %s−%s = %+.4f" % (a, b, want),
        abs(got - want) < 5e-5 and (s4(want) in t or f4(abs(want)) in t),
        "实算 %+.4f" % got)
chk("M4 与 M5 的差 0.059",
    abs((mt["M4"]["argmax_auroc"]["mean"] - mt["M5"]["argmax_auroc"]["mean"]) - 0.0590) < 5e-5
    and "0.059" in t)

# 2. 九条确认性对比里讲解稿引到的那条
st = L("t23_stats_v2.json")["comparisons"]
c0 = [c for c in st if c["a"] == "M4" and c["b"] == "M0"][0]
chk("M4 对 M0 %+.4f [%+.4f, %+.4f]" % (c0["diff_mean"], c0["ci95"][0], c0["ci95"][1]),
    s4(c0["diff_mean"]) in t and f4(c0["ci95"][0]) in t and s4(c0["ci95"][1]) in t,
    "10/10 同向：%s" % ("是" if c0.get("sign_pos", 0) == 10 or c0.get("n_same_sign", 0) == 10 else "待核"))
chk("九条确认性对比全部判优越", all(c.get("verdict") == "优越" for c in st),
    "判读取值：%s" % sorted(set(c.get("verdict") for c in st)))

# 3. 表 3 三块（t76_result.json）
d76 = L("t76_result.json")
nb = d76["blocks"]["t76_notext"]
chk("块一 配对差 −0.2996 [−0.3138, −0.2851] 劣于基准",
    s4(nb["delta_mean"]) in t and f4(nb["ci95_by_paper"][0]) in t
    and f4(nb["ci95_by_paper"][1]) in t and "劣于基准" in t,
    "%s [%s, %s] %s" % (s4(nb["delta_mean"]), f4(nb["ci95_by_paper"][0]),
                        f4(nb["ci95_by_paper"][1]), nb["verdict_vs_equiv"]))
chk("块一 逐 seed AUROC 0.5000 / 0.5009 / 0.5000",
    all(f4(x["auroc_var"]) in t for x in nb["per_seed"]))
att = d76["blocks"]["t76_attn"]
chk("块三 配对差 +0.0023 [−0.0039, +0.0081] 等价",
    s4(att["delta_mean"]) in t and f4(att["ci95_by_paper"][0]) in t
    and s4(att["ci95_by_paper"][1]) in t and "等价" in t)
chk("块三 逐 seed 差 +0.0066 / −0.0018 / +0.0021",
    all(s4(x["delta"]) in t for x in att["per_seed"]))

# 4. 表 3 块一/块二的基准逐 seed 值与块二 Macro-F1（跑批产物 → t36_redraw.json）
rd = L("t36_redraw.json")
tb = rd["table3_relation_ablation"]
arms = tb["arms"] if "arms" in tb else tb
base5 = arms.get("M0|3t", {})
chk("块二 基准（5 seed）Macro-F1 0.7185",
    abs(base5.get("macro_f1", {}).get("mean", -1) - 0.7185) < 5e-5 and "0.7185" in t,
    "产物 %.4f" % base5.get("macro_f1", {}).get("mean", float("nan")))
for key, want_mf1, want_d in [("M0|3t|no_ewrite", 0.7130, 0.0027),
                              ("M0|3t|no_eabout", 0.7047, -0.0051),
                              ("M0|3t|no_ereview", 0.7235, 0.0053)]:
    a = arms.get(key, {})
    got_d = a.get("delta_vs_base", {}).get("mean", float("nan"))
    chk("块二 %s Macro-F1 %.4f / 配对差 %+.4f" % (key, want_mf1, want_d),
        abs(a.get("macro_f1", {}).get("mean", -1) - want_mf1) < 5e-5
        and abs(got_d - want_d) < 5e-5
        and f4(want_mf1) in t and s4(want_d) in t,
        "产物 F1 %.4f 差 %+.4f" % (a.get("macro_f1", {}).get("mean", float("nan")), got_d))

# 无残差底座（论文原配置）的三个配对差
dn = L("d_nores_stats.json")["comparisons"]
want = {"no_ewrite": -0.0037, "no_eabout": -0.0094, "no_ereview": 0.0018}
for c in dn:
    tag = str(c.get("b", "")) + str(c.get("a", ""))
    for k, v in want.items():
        if k in tag and "nores" in tag:
            chk("无残差底座去 %s 配对差 %+.4f" % (k, v),
                abs(c["diff"] - v) < 5e-5 and s4(v) in t,
                "产物 %+.4f [%+.4f, %+.4f] %s" % (c["diff"], c["ci95"][0],
                                                  c["ci95"][1], c.get("verdict_vs_equiv")))

# 5. 超参数七旋钮（图 5 素材）
f5 = L("t36_fig5.json")["curves"]
m4 = mt["M4"]["argmax_auroc"]
for knob, vals in f5.items():
    ok = all(f4(v["mean"]) in t for v in vals.values())
    ds = {k: v["mean"] - m4["mean"] for k, v in vals.items()}
    ok = ok and all(abs(round(d, 4) - d) < 5e-5 or s4(round(d, 4)) in t for d in ds.values())
    chk("超参 %s（%d 档，Δ 相对 M4）" % (knob, len(vals)), ok,
        " | ".join("%s %.4f (%s)" % (k, v["mean"], s4(round(v["mean"] - m4["mean"], 4)))
                   for k, v in vals.items()))
chk("参考线 M4 %.4f±%.4f" % (m4["mean"], m4["sd"]),
    f4(m4["mean"]) in t and f4(m4["sd"]) in t, "n=%d" % mt["M4"]["n_seeds"])

# 6. 训练集比例三档与编码器三档
sb = rd["setting_table_blocks"]["blocks"]
for k, name in [("all_2type_paper(主口径,同 3 seed)", "70/15/15"),
                ("all_2type_paper_r6020", "60/20/20"),
                ("all_2type_paper_r8010", "80/10/10")]:
    chk("训练集比例 %s → %.4f" % (name, sb[k]["auroc"]["mean"]),
        f4(sb[k]["auroc"]["mean"]) in t)
for k in ["enc_minilm", "enc_bgebase", "enc_bgelarge"]:
    chk("编码器 %s → %.4f" % (k, sb[k]["auroc"]["mean"]), f4(sb[k]["auroc"]["mean"]) in t)

# 7. 数据规模与划分（讲解稿 §1.1）
import pandas as pd
df = pd.read_csv(os.path.join("Full Experiments", "code", "data", "rebu_reviews",
                              "dataset0416_rebuttal.csv"))
ok_nums = all(x in t for x in ["13,747", "7,155", "6,592", "6,359", "796", "3,650", "2,942",
                               "2,896", "2,027", "434", "435", "9,629", "2,051", "2,067",
                               "992", "1,075"])
chk("数据规模与划分共 16 个数", ok_nums and len(df) == 13747,
    "CSV 行数 %d；假率 %.4f" % (len(df), (df.label == 1).mean()))

# 8. 对照与指纹（讲解稿的问答部分引到）
chk("自建对照：事实核查 0.5388~0.5987、近重复 0.7571",
    all(x in t for x in ["0.5388", "0.5987", "0.7571"]))
t75 = L("t75_neut_result.json")["summary"]
chk("去模板词 0.9346→0.9297（Δ−0.0048）",
    f4(0.9346) in t and f4(0.9297) in t and "−0.0048" in t,
    "产物 Δ %+.4f±%.4f" % (t75["auroc_all_delta"]["mean"], t75["auroc_all_delta"]["sd"]))
chk("指纹词 11 个 / 56.46% / 关键词 0.626 / 剔除后 0.9112 与 0.7512",
    all(x in t for x in ["11 个", "56.46%", "0.626", "0.9112", "0.7512"]))

# 9. 稳健性（问答第 12 条引到的三个数）
chk("换划分：来源分组 0.9432、剔除 400 篇 0.9282、长度匹配 +0.2239",
    all(x in t for x in ["0.9432", "0.9282", "+0.2239"]))
chk("部署先验：1% 下 6.5% / 73.7%",
    all(x in t for x in ["73.7%", "6.5%"]))

# 10. 风格与规模（正文部分不含仓库路径与内部编号；查证索引那一节是给自己用的，允许写路径）
_APP = "## 附三：数字查证索引"
body = t.split(_APP)[0] if _APP in t else t
chk("正文无仓库路径与内部编号（查证索引除外）",
    not any(x in body for x in ["Full Experiments", "results/", ".json", ".py",
                                "t21_", "t36_", "t76_"]),
    "查证索引节 %s" % ("存在" if _APP in t else "缺失"))
chk("无行话「臂」（只允许出现在那条红线里）",
    t.count("臂") == t.count("不要用「臂」这个行话"),
    "出现 %d 次" % t.count("臂"))
chk("无破折号", "——" not in t)
chk("规模 342 run / 约 66 GPU 小时", "342" in t and "66" in t)

print("\nFAIL 共 %d 项；行数 %d" % (bad, len(t.split("\n"))))
