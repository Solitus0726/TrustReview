# P7 逐项验收自检：把实验计划里 P7 四任务的验收标准变成可执行的检查，逐条输出 PASS/FAIL。
# 用法：在仓库根目录执行  D:\Python\python.exe "Full Experiments\code\verify_p7.py"

import csv
import json
import os
import re
import sys

R = os.path.join("Full Experiments", "results")
res = []


def chk(task, item, ok, detail=""):
    res.append((task, item, bool(ok), detail))


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh) if name.endswith(".json") else open(p, encoding="utf-8").read()


# ---------------------------------------------------------------- T7.1
t71 = load("T7.1-统计总表.md") or ""
t71j = load("t71_stats.json") or {}
t23 = load("t23_stats_v2.json") or {}
comp = t23.get("comparisons", [])
chk("T7.1", "9 条确认性对比齐备", len(comp) == 9, "n=%d" % len(comp))
chk("T7.1", "9 条判读全为三值之一",
    all(c.get("verdict") in ("优越", "等价", "不确定") for c in comp),
    str(sorted({c.get("verdict") for c in comp})))
chk("T7.1", "多重比较用 Holm（有 p_holm 字段）", all("p_holm" in c for c in comp))
bad = [w for w in ["区间完全落在", "差值为正且区间", "方向不明确"] if w in t71]
chk("T7.1", "判读用词已统一（无旧措辞残留）", not bad, str(bad))
chk("T7.1", "总表含三值用词", all(w in t71 for w in ["优越", "等价", "不确定"]))
chk("T7.1", "不确定项未进结论段",
    "不确定" not in t71.split("## 2")[1].split("## 3")[0] if "## 2" in t71 else False,
    "第 2 节（确认性）内不出现「不确定」")

# ---------------------------------------------------------------- T7.2
t72 = load("T7.2-表图定稿与口径复核.md") or ""
t72j = load("t72_tables.json") or {}
tbl1 = t72j.get("table1", {})
chk("T7.2", "表 1 更正为 13,747", tbl1.get("all", {}).get("total") == 13747,
    "total=%s" % tbl1.get("all", {}).get("total"))
chk("T7.2", "表 1 的 AI-led 真评审为 796", tbl1.get("ai_led", {}).get("real") == 796)
sec1 = t72.split("## 1. 七项口径复核")[1].split("## 2.")[0] if "## 1. 七项口径复核" in t72 else ""
rows7 = [ln for ln in sec1.splitlines() if ln.startswith("| ") and "---" not in ln]
# 定稿清单 16 项里 T11（融合表）已取消、无指标可核，故复核表应有 15 行
chk("T7.2", "七项复核表覆盖全部在用表图（15 行）", len(rows7) - 1 == 15,
    "行数=%d（T11 融合表已取消，不列入）" % (len(rows7) - 1))
chk("T7.2", "每行都回答了七项（列数=8）",
    all(ln.count("|") >= 9 for ln in rows7[1:]), "含表头与分隔行")
chk("T7.2", "5 条定性案例齐备", len(t72j.get("cases", [])) == 5,
    "n=%d" % len(t72j.get("cases", [])))
sec9 = t72.split("## 9. 定性案例")[1].split("## 10.")[0] if "## 9. 定性案例" in t72 else ""
chk("T7.2", "每条案例都标了「对不上的地方」与「位置」",
    sec9.count("- **对不上的地方**：") == 5 and sec9.count("- **位置**：") == 5,
    "对不上=%d 位置=%d" % (sec9.count("- **对不上的地方**："), sec9.count("- **位置**：")))
chk("T7.2", "含 1 条模型漏检案例（如实报告）", "模型漏检" in sec9)
cs = load("t72_case_score.json")
chk("T7.2", "案例判读已结算（命中率与一致率都有数字）",
    bool(cs) and "hit_rate" in cs and "agreement_with_model_detection" in cs,
    ("" if not cs else "命中 %d/%d=%.2f；一致 %d/%d=%.2f"
     % (cs["n_human_correct"], cs["n_cases"], cs["hit_rate"],
        cs["n_agree_with_model"], cs["n_cases"], cs["agreement_with_model_detection"])))
chk("T7.2", "两个数分开报且写明样本量局限（不写成 100% 准确）",
    "不得写成「100% 准确」" in t72 and "Wilson" in t72 and "定位对了不等于检测对了" in t72)
chk("T7.2", "判读理由已留档", os.path.exists(os.path.join(R, "t72_case_verdicts.tsv")))
chk("T7.2", "融合表标为取消", "取消" in t72 and "融合表" in t72)
plan = open("实验方案.md", encoding="utf-8").read()
chk("T7.2", "方案 §10 产出物清单同步标注融合表取消", "融合表已取消" in plan)
figs = [f for f in os.listdir(os.path.join(R, "figs")) if f.startswith("t72_")]
chk("T7.2", "四张新图齐备", len(figs) == 4, str(sorted(figs)))
chk("T7.2", "盲判表单存在", os.path.exists(os.path.join(R, "T7.2-案例判读表.html")))
sc = t72j.get("rq8") or []
chk("T7.2", "捷径审计已入库", os.path.exists(os.path.join(R, "t72_shortcut_audit.json")))

# ---------------------------------------------------------------- T7.3
t73 = load("T7.3-断言核对与符号修订清单.md") or ""
t73j = load("t73_assertions.json") or {}
A = t73j.get("assertions", [])
chk("T7.3", "断言核对表条目齐备（≥11）", len(A) >= 11, "n=%d" % len(A))
for name, pat in [("A1 摘要 outperforming LLMs", "outperforming"),
                  ("A2 贡献点 2 的 reviewer", "structural interactions among reviewers"),
                  ("A3 贡献点 3 的 first dataset", "first dataset"),
                  ("A4 训练集比例 7:2:1", "7:2:1"),
                  ("A5 图 5 结论句", "learn spurious"),
                  ("A6 表 2 的 TrustReview 行", "80.39  80.39  87.38")]:
    hit = any(pat in a["text"] for a in A) or pat in t73
    chk("T7.3", "必改项在表里：" + name, hit)
chk("T7.3", "表 2 行改为均值±标准差已写入处置建议",
    any("均值±标准差" in a["suggest"] for a in A))
S = t73j.get("symbols", [])
chk("T7.3", "符号修订清单 ≥9 条（v2 的八处 + 新发现）", len(S) >= 9, "n=%d" % len(S))
chk("T7.3", "每条都有落实状态",
    all(s[5] in ("已定稿（数字已核）", "交项目组", "无法核实（来源疑在早期回复材料）", "需同步")
        or "定稿" in s[5] for s in S),
    str(sorted({s[5] for s in S})))
chk("T7.3", "R4-3 / R4-7 对应条目可核", "R4-3" in t73 and "R4-7" in t73)
ds = t73j.get("dataset_compare") or {}
chk("T7.3", "数据集对照表素材齐备（≥10 项）", len((ds.get("rows") or [])) >= 10,
    "n=%d" % len(ds.get("rows") or []))
chk("T7.3", "已判定 first dataset 不成立并给改法",
    "不再站得住" in (ds.get("impact") or "") and "首个" in (ds.get("impact") or ""))
chk("T7.3", "查不到的项标注为未确认而非编造",
    "未确认" in (ds.get("impact") or ""))

# ---------------------------------------------------------------- T7.4
rp = os.path.join(R, "T7.4-run总表.tsv")
rows = list(csv.DictReader(open(rp, encoding="utf-8"), delimiter="\t")) if os.path.exists(rp) else []
chk("T7.4", "run 总表存在且行数 ≥342", len(rows) >= 342, "n=%d" % len(rows))
for col, name in [("arm_label", "tag/组"), ("seed", "seed"), ("acc", "指标"),
                  ("status", "状态"), ("epochs", "真实 epoch"), ("wall_s", "墙钟")]:
    miss = [r for r in rows if r.get(col, "") in ("", "None") and r.get("status") == "done"]
    chk("T7.4", "done 的 run 都有 " + name, not miss, "缺 %d 个" % len(miss))
chk("T7.4", "incomplete 的 run 已被同组同 seed 的重跑替代",
    all(any(r2["arm_label"] == r["arm_label"] and r2["seed"] == r["seed"]
            and r2["status"] == "done" for r2 in rows)
        for r in rows if r["status"] != "done"))
man = os.path.join(R, "server_archive_manifest.tsv")
if os.path.exists(man):
    mr = list(csv.DictReader(open(man, encoding="utf-8"), delimiter="\t"))
    nfile = sum(1 for r in mr if r.get("verified") == "ok")
    chk("T7.4", "内容摘要清单：真实文件全部核对一致",
        nfile > 2000 and all(r.get("verified") in ("ok", "-", None) for r in mr),
        "%d 个文件一致" % nfile)
ar = t72j.get("figs") if t72j else None
t74 = load("T7.4-归档与run总表.md") or ""
chk("T7.4", "产物索引覆盖案例图与全部表图（含 4 张 t72 图）",
    all(f.split(os.sep)[-1] in t74 for f in (ar or {}).values()) if ar else False)
chk("T7.4", "产物索引无缺失项", "**缺**" not in t74)

# ---------------------------------------------------------------- 输出
print("%-6s %-46s %-5s %s" % ("任务", "验收项", "结果", "说明"))
print("-" * 100)
nfail = 0
for task, item, ok, detail in res:
    if not ok:
        nfail += 1
    print("%-6s %-46s %-5s %s" % (task, item, "PASS" if ok else "FAIL", detail))
print("-" * 100)
print("共 %d 项，PASS %d，FAIL %d" % (len(res), len(res) - nfail, nfail))
sys.exit(1 if nfail else 0)
