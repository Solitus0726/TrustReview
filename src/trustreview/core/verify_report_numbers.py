# 交付前关键数字复核：把报告里的数字与入库产物逐条对一遍。
import io
import json
import os

R = "Full Experiments/results"
t = io.open("初次投稿/完整改进实验/改进实验报告.md", encoding="utf-8").read()


def L(n):
    with io.open(os.path.join(R, n), encoding="utf-8") as fh:
        return json.load(fh)


mt = L("t21_main_table.json")["summary"]
st = L("t23_stats_v2.json")["comparisons"]
rd = L("t36_redraw.json")["table3_relation_ablation"]["arms"]
ppv = L("t52_ppv.json")
sc = L("t72_shortcut_audit.json")
nu = L("t75_neut_result.json")
cs = L("t72_case_score.json")
ag = L("audit_spotcheck.agreement.json")
arc = L("t74_archive.json")["run_total"]
t44 = L("t44_t45.json")["cells"]

checks = []
# 主表八组
for a, f1, acc, au in [("M0", 0.7305, 0.7388, 0.8169), ("M1", 0.7690, 0.7716, 0.8544),
                       ("M2", 0.8283, 0.8291, 0.9083), ("M3", 0.8501, 0.8506, 0.9248),
                       ("M4", 0.8614, 0.8619, 0.9346), ("M5", 0.7892, 0.7904, 0.8756),
                       ("M6", 0.7794, 0.7811, 0.8659), ("M7", 0.7365, 0.7440, 0.8170)]:
    s = mt[a]
    checks.append(("%s F1/Acc/AUROC" % a,
                   abs(s["argmax_macro_f1"]["mean"] - f1) < 5e-5
                   and abs(s["argmax_acc"]["mean"] - acc) < 5e-5
                   and abs(s["argmax_auroc"]["mean"] - au) < 5e-5,
                   "报告 %.4f/%.4f/%.4f vs 产物 %.4f/%.4f/%.4f"
                   % (f1, acc, au, s["argmax_macro_f1"]["mean"],
                      s["argmax_acc"]["mean"], s["argmax_auroc"]["mean"])))

# 头号结论
c0 = st[0]
checks.append(("M4-M0 = +0.1176 / [+0.1041, +0.1321]",
               abs(c0["diff_mean"] - 0.1176) < 5e-5 and "+0.1176" in t
               and "+0.1041, +0.1321" in t,
               "产物 %.4f [%.4f, %.4f]" % (c0["diff_mean"], c0["ci95"][0], c0["ci95"][1])))

# 表 3
checks.append(("表3 配对差 +0.0027/-0.0051/+0.0053",
               "+0.0027" in t and "−0.0051" in t and "+0.0053" in t,
               "产物 %.6f / %.6f / %.6f" % (rd["M0|3t|no_ewrite"]["delta_vs_base"]["mean"],
                                            rd["M0|3t|no_eabout"]["delta_vs_base"]["mean"],
                                            rd["M0|3t|no_ereview"]["delta_vs_base"]["mean"])))

# PPV 三类
pt = {k: [p for p in ppv["curves"][k]["points"] if abs(p["threshold"] - 0.473) < 0.001][0]
      for k in ["all", "llm", "orig_concat"]}
checks.append(("PPV 表 6.5 / 73.7 / 5.1",
               all(x in t for x in ["6.5%", "73.7%", "5.1%"]),
               "产物 %.4f / %.4f / %.4f" % (pt["all"]["ppv_0.01"], pt["llm"]["ppv_0.01"],
                                            pt["orig_concat"]["ppv_0.01"])))
checks.append(("PPV 上限 45.7 / 15.4",
               "45.7%" in t and "15.4%" in t,
               "产物 %.4f / %.4f" % (max(p["ppv_0.01"] for p in ppv["curves"]["all"]["points"]),
                                     max(p["ppv_0.01"] for p in ppv["curves"]["orig_concat"]["points"]))))
checks.append(("测试集假率 48%, 全库假率非 53%",
               "48%" in t and "53%" not in t,
               "产物 %.4f" % ppv["corpus_prior"]["prevalence"]))

# 模板指纹
checks.append(("11 词 / 56.46% / 10,805 行",
               sc["n_fingerprint_tokens"] == 11 and "56.46%" in t and "10,805" in t,
               "%d 词 / %.4f / %d 行" % (sc["n_fingerprint_tokens"], sc["coverage_llm_fake"],
                                         sc["n_rows"] - sc["n_llm_fake"])))
checks.append(("0.626 / 262 行 / 0.9112 / 0.7512",
               "0.626" in t and "262" in t and "0.9112" in t and "0.7512" in t,
               "产物 %.4f / %d / %.4f / %.4f"
               % (sc["baseline_keyword_auroc_all"], sc["arms"]["M4"]["n_test_rows_removed"],
                  sc["arms"]["M4"]["auroc_clean_mean"], sc["arms"]["M0"]["auroc_clean_mean"])))
checks.append(("去模板词 0.9346->0.9297 (-0.0048)",
               "0.9297" in t and "0.0048" in t,
               "产物 %.4f -> %.4f" % (nu["summary"]["auroc_all_orig"]["mean"],
                                      nu["summary"]["auroc_all_neut"]["mean"])))

# 判读与抽检
checks.append(("案例 5/5 与一致率 4/5、[0.38, 0.96]",
               "5/5" in t and "4/5" in t and "0.38, 0.96" in t,
               "产物 %d/%d, %d/%d, [%.4f, %.4f]"
               % (cs["n_human_correct"], cs["n_cases"], cs["n_agree_with_model"], cs["n_cases"],
                  cs["agreement_wilson95"][0], cs["agreement_wilson95"][1])))
checks.append(("45 条抽检 0.8667/0.9333/0.9778",
               all(x in t for x in ["0.8667", "0.9333", "0.9778"]),
               "产物 %.4f / %.4f / %.4f" % (ag["content_consistency"]["agreement"],
                                            ag["quality"]["agreement"], ag["human_like"]["agreement"])))

# 规模与负面数字
checks.append(("342 run / 66.0 GPU 小时",
               "342" in t and "66" in t,
               "产物 %d run / %.1f h" % (arc["n_runs"], arc["gpu_hours_sum"])))
checks.append(("掺半负格 -0.1383 / -0.0985",
               "0.1383" in t and "0.0985" in t,
               "产物 %.4f / %.4f" % (t44["allfake_paper@"]["delta_paired_mean"],
                                     t44["legit_hetero_p25@"]["delta_paired_mean"])))
checks.append(("极短评审 0.1552（87 条）",
               "0.1552" in t and "87" in t,
               "产物 %.4f n=%d" % (mt["M4"]["error_decomposition"]["极短(<100词)"]["误伤率"],
                                   mt["M4"]["error_decomposition"]["极短(<100词)"]["n_rows"])))

bad = 0
for name, ok, detail in checks:
    if not ok:
        bad += 1
    print("%-36s %s  %s" % (name, "OK  " if ok else "FAIL", detail))
print("\n共 %d 项，FAIL %d" % (len(checks), bad))
