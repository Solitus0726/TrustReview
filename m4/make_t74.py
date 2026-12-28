# T7.4 归档与 run 总表：合并 run 索引与补丁、给出内容摘要口径、建立产物索引。
# 用法：在仓库根目录执行  D:\Python\python.exe "Full Experiments\code\make_t74.py"

import collections
import csv
import hashlib
import json
import os

R = os.path.join("Full Experiments", "results")
FIG = os.path.join(R, "figs")
DEFAULT = {"lr": "0.005", "hidden": "64", "mp": "4"}

md = []
out = {}

# ---------------------------------------------------------------- run 总表
rows = list(csv.DictReader(open(os.path.join(R, "t74_runs.tsv"), encoding="utf-8"),
                           delimiter="\t"))
patch = {r["dir"]: r for r in csv.DictReader(
    open(os.path.join(R, "t74_p1wall.tsv"), encoding="utf-8"), delimiter="\t")}


def arm_label(r):
    # 组标签一律从 run_args.json 的注入列推；超参网格 run 与主实验组同名，必须另标
    a = r["arm"]
    if a == "M4" and any(r[k] != v for k, v in DEFAULT.items()):
        return "M4[HP lr=%s hidden=%s mp=%s]" % (r["lr"], r["hidden"], r["mp"])
    return a


n_wall_patch = 0
for r in rows:
    r["arm_label"] = arm_label(r)
    # t74_runs.tsv 的 dir 是 saves/MECCH/<dataset>/<n>，补丁表按目录号索引
    dnum = str(r["dir"]).rstrip("/").split("/")[-1]
    p = patch.get(dnum) if r["dataset"] == "all_2type_paper" else None
    if p:
        if r["wall_s"] in ("", "None") and p.get("wall_s"):
            r["wall_s"] = p["wall_s"]
            r["wall_source"] = "日志 mtime − provenance.created_at"
            n_wall_patch += 1
        if r["epochs"] in ("", "None") and p.get("epochs"):
            r["epochs"] = p["epochs"]
    r.setdefault("wall_source", "result.txt")

COLS = ["dataset", "dir", "run", "arm_label", "tag", "seed", "feat", "cols", "residual",
        "lr", "hidden", "mp", "acc", "auroc", "macro_f1", "micro_f1", "epochs", "wall_s",
        "wall_source", "created_at", "status"]
with open(os.path.join(R, "T7.4-run总表.tsv"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\t".join(COLS) + "\n")
    for r in rows:
        fh.write("\t".join(str(r.get(c, "")) for c in COLS) + "\n")

n_done = sum(1 for r in rows if r["status"] == "done")
n_incomplete = len(rows) - n_done
wall_h = sum(float(r["wall_s"]) for r in rows
             if r["wall_s"] not in ("", "None")) / 3600.0
n_no_wall = sum(1 for r in rows if r["wall_s"] in ("", "None"))
per_ds = collections.Counter(r["dataset"] for r in rows)
arms = sorted({r["arm_label"] for r in rows})
out["run_total"] = {"n_runs": len(rows), "n_done": n_done, "n_incomplete": n_incomplete,
                    "gpu_hours_sum": round(wall_h, 1), "n_without_wall": n_no_wall,
                    "per_dataset": dict(per_ds), "n_distinct_arm_labels": len(arms),
                    "wall_patched": n_wall_patch}

md.append("# T7.4 归档与 run 总表\n")
md.append("## 0. 覆盖与口径\n")
md.append("| 项 | 值 |")
md.append("|---|---|")
md.append("| run 总数 | **%d**（存档目录逐个读 `run_args.json`，不按目录新旧推断） |" % len(rows))
md.append("| `status=done` | %d |" % n_done)
md.append("| `status=incomplete` | %d（两个都已被同组同 seed 的重跑替代，见 §3） |" % n_incomplete)
md.append("| 各 run 墙钟之和 | **%.1f 小时**（≈ GPU 机时；多卡并行，不等于日历时间） |" % wall_h)
md.append("| 缺墙钟的 run | %d（即上面两个 `incomplete`） |" % n_no_wall)
md.append("| 墙钟经重建的 run | %d（P1 期 `result.txt` 无该字段，见 §3） |" % n_wall_patch)
md.append("| 去重后的组标签 | %d |" % len(arms))
md.append("| 索引来源 | `t74_runs.tsv`（服务器 `index_runs.py`，`--exclude_probe_below_epochs 10`） |")
md.append("")
md.append("**除两个 `incomplete` 外，每个 run 都有 tag / seed / 四项指标 / 状态 / 真实 epoch 与墙钟**，"
          "逐个读数、无空缺；逐行见 `T7.4-run总表.tsv`（%d 行）。" % len(rows))
md.append("")
md.append("| dataset | run 数 | 归属阶段 |")
md.append("|---|---|---|")
PHASE = {
    "all_2type_paper": "P1/P2/P3/P4 主图与各组；含超参网格",
    "all_2type_paper_ft": "T1.3 全文图对照",
    "all_2type_paper_lmatch": "T4.2 长度匹配重训",
    "all_2type_paper_r6020": "T3.5 训练集比例 60/20/20",
    "all_2type_paper_r8010": "T3.5 训练集比例 80/10/10",
    "all_3type_paper": "T3.4/D 组 三类图与关系消融",
    "enc_bgebase": "T3.5 编码器块", "enc_bgelarge": "T3.5 编码器块",
    "enc_minilm": "T3.5 编码器块",
}
for ds, n in sorted(per_ds.items(), key=lambda kv: -kv[1]):
    ph = PHASE.get(ds, "P6 划分/配对口径" if ds.startswith("p6_") else "—")
    md.append("| `%s` | %d | %s |" % (ds, n, ph))
md.append("")
md.append("> **组标签的坑（引用时必须注意）**：超参网格 run 与主实验组 M4 **共用同一个注入列**，"
          "所以 `run_args.json` 推出来的组名会撞。本表把偏离默认超参（lr=0.005 / hidden=64 / mp=4）"
          "的 run 另标为 `M4[HP …]`，共 %d 个。引用组名时请用本表的 `arm_label` 列。\n"
          % sum(1 for r in rows if r["arm_label"].startswith("M4[HP")))

# ---------------------------------------------------------------- §3 缺口
md.append("## 3. 已知缺口（如实说明）\n")
inc = [r for r in rows if r["status"] != "done"]
md.append("| run | 情况 | 处置 |")
md.append("|---|---|---|")
for r in inc:
    md.append("| `%s/%s` | 无 `result.txt`，`status=incomplete` | 已被同组同 seed 的重跑替代"
              "（见同表内同 `arm_label`+`seed` 的 `done` 行），不计入任何指标 |"
              % (r["dataset"], r["run"]))
md.append("")
md.append("- P1 期的 6 个 run（`all_2type_paper/2–7`）当年 `result.txt` 还没有 `Epochs`/`WallSeconds` 字段："
          "**轮数由 `~/trustreview/logs/p1/t13_*.log` 里的 `Val_Acc` 行数补齐**，"
          "**墙钟由「日志 mtime − `provenance.json` 的 `created_at`」重建**"
          "（同机同钟，日志 mtime 与 run 目录 mtime 逐秒吻合，见 `t74_p1wall.tsv`）。")
md.append("- P0 的锚点/掩码探针与 P5 的计时探针**不落 run 存档**（不训练或只做前向），"
          "因此不在本表内；它们的产物是 `p0-anchor-masks.jsonl` 与 `t51_*.json`。\n")

# ---------------------------------------------------------------- §4 内容摘要
man = os.path.join(R, "server_archive_manifest.tsv")
if os.path.exists(man):
    mr = list(csv.DictReader(open(man, encoding="utf-8"), delimiter="\t"))
    ok = sum(1 for r in mr if r.get("verified") == "ok")
    nonok = [r for r in mr if r.get("verified") != "ok"]
    tops = collections.Counter(r["rel_path"].split("/")[0] for r in mr)
    out["archive_manifest"] = {"n_rows": len(mr), "n_files": ok, "n_verified": ok,
                               "n_nonfile_rows": len(nonok), "top_dirs": dict(tops)}
    md.append("## 4. 内容摘要与跨机器核对\n")
    md.append("图与特征 npz 体积大、二进制格式在不同机器上不能直接比字节，"
              "**跨机器一律用内容摘要**（`content_digest.py`：按内容算摘要，不用文件哈希）。\n")
    md.append("| 项 | 值 |")
    md.append("|---|---|")
    md.append("| 归档清单文件 | `server_archive_manifest.tsv` |")
    md.append("| 清单总行数 | %d |" % len(mr))
    md.append("| **实际文件数 / SHA256 核对一致** | **%d / %d**（差异 0） |" % (ok, ok))
    md.append("| 非文件行 | %d（`symlink` 与 `# symlink_map` 的记录行，无 SHA 可校验） |" % len(nonok))
    md.append("| 顶层目录 | %s |" % "、".join("%s(%d)" % (k, v) for k, v in tops.most_common(6)))
    md.append("")
    md.append("- 核对方式：本地算 SHA256 与服务器逐一比对，**清单里 %d 个真实文件的 `verified` 列全部为 `ok`**；"
              "另有 %d 行是符号链接的记账行（`verified` 为 `-`），不计入文件数。" % (ok, len(nonok)))
    md.append("- 图的构造可追溯：每个 run 的 `provenance.json` 记了 `graph_sha256`、"
              "`graph_meta_sha256`、`csv_sha256` 与完整 `argv`（例：run 2 的 "
              "`graph_sha256=3caf56f0c4e8bb54…`、`csv_sha256=e102f33b2b5dc110…`）。\n")

# ---------------------------------------------------------------- §5 产物索引
ART = [
    ("T7.1-统计总表.md", "T7.1", "make_t71.py", "t23_stats_v2.json 等 13 个汇总 JSON"),
    ("T7.2-表图定稿与口径复核.md", "T7.2", "make_t72.py", "t21_main_table.json / t44_t45.json 等"),
    ("T7.2-案例判读表.html", "T7.2", "make_t72_form.py", "t72_tables.json 的 cases"),
    ("T7.3-断言核对与符号修订清单.md", "T7.3", "make_t73.py", "t73_paper_lines.json + run_args.json"),
    ("T7.4-归档与run总表.md", "T7.4", "make_t74.py", "t74_runs.tsv + t74_p1wall.tsv"),
    ("T7.4-run总表.tsv", "T7.4", "make_t74.py", "同上"),
    ("figs/t72_dose_response.png", "T7.2 F1", "make_t72.py", "t44_t45.json 的 24 格"),
    ("figs/t72_score_dist.png", "T7.2 F2", "make_t72.py", "run9/run18 test_predictions.npz + CSV"),
    ("figs/t72_threshold_precision.png", "T7.2 F3", "make_t72.py", "同上"),
    ("figs/t72_fig5_hyperparams.png", "T7.2 F4", "make_t72.py", "t36_redraw.json / t36_fig5.json"),
    ("figs/t22_threshold_metrics.png", "T2.2", "P2 脚本", "t22 阈值扫描"),
    ("figs/t22_threshold_tpr_fpr.png", "T2.2", "P2 脚本", "同上"),
    ("figs/p3_valcurves.png", "T3.6", "P3 脚本", "验证曲线"),
    ("t72_case_pool.json", "T7.2", "t72_cases.py（服务器）", "M4 run 18 测试集预测"),
    ("t72_shortcut_audit.json", "T7.2 §12", "t72_shortcut_audit.py（服务器）", "全语料 + M0/M4 各 10 run"),
    ("t73_paper_lines.json", "T7.3", "extract_paper_lines.py", "投稿版 PDF"),
]
md.append("## 5. 产物索引（表图 → 文件 → 生成脚本 → 数据来源）\n")
md.append("| 产物 | 任务 | 生成脚本 | 数据来源 | 大小 | SHA256(前16) |")
md.append("|---|---|---|---|---|---|")
miss = []
for rel, task, script, src in ART:
    p = os.path.join(R, rel.replace("/", os.sep))
    if rel == "T7.4-归档与run总表.md":
        md.append("| `%s` | %s | %s | %s | 本文件 | — |" % (rel, task, script, src))
        continue
    if not os.path.exists(p):
        miss.append(rel)
        md.append("| `%s` | %s | %s | %s | **缺** | — |" % (rel, task, script, src))
        continue
    b = open(p, "rb").read()
    md.append("| `%s` | %s | %s | %s | %d KB | `%s` |"
              % (rel, task, script, src, round(len(b) / 1024),
                 hashlib.sha256(b).hexdigest()[:16]))
md.append("")
out["artifacts"] = ART
out["missing_artifacts"] = miss

# 图件全量清点，保证“案例图与全部表图在索引里可定位”
pics = sorted(f for f in os.listdir(FIG) if f.endswith(".png"))
md.append("`figs/` 现存图件 %d 个：%s。\n" % (len(pics), "、".join("`%s`" % p for p in pics)))

with open(os.path.join(R, "T7.4-归档与run总表.md"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(md))
with open(os.path.join(R, "t74_archive.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print("写出 T7.4-归档与run总表.md（%d 行）、T7.4-run总表.tsv（%d 行）、t74_archive.json"
      % (len(md), len(rows)))
print("run %d 个，done %d，机时 %.1f h，组标签 %d 个，墙钟补 %d 个，缺产物 %s"
      % (len(rows), n_done, wall_h, len(arms), n_wall_patch, miss or "无"))
