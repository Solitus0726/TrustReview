# 把文档里的「臂」统一改成「组」（用户 2026-09-24 要求：臂是行话，项目组可能看不懂）。
# 只改散文类文档；实验日志（只增不改）、冻结目录、历史阶段报告、JSON/TSV 的键名一律不动。
# 用法：D:\Python\python.exe "Full Experiments/code/rename_arm_to_group.py" [--apply]

import io
import os
import re
import sys

FILES = [
    "实验方案.md",
    "实验计划.md",
    "Full Experiments/results/T7.1-统计总表.md",
    "Full Experiments/results/T7.2-表图定稿与口径复核.md",
    "Full Experiments/results/T7.3-断言核对与符号修订清单.md",
    "Full Experiments/results/T7.4-归档与run总表.md",
    "Full Experiments/results/复现清单.md",
    "Full Experiments/results/审稿意见回应度盘点.md",
]

# 生成脚本也要改，否则下次重新生成会把措辞退回去（这三个是纯本地生成器）
GEN_SCRIPTS = [
    "Full Experiments/code/make_t71.py",
    "Full Experiments/code/make_t72.py",
    "Full Experiments/code/make_t74.py",
]

# 长词优先；带「变体」的几处是因为直接换成「组」会读成「组的无图组」这种叠字
SUBS = [
    ("边权消融臂", "边权消融组"),
    ("结构对照臂", "结构对照组"),
    ("语义版臂", "语义版组"),
    ("因子化臂共用代码", "因子化变体共用代码"),
    ("无图臂规格", "无图变体规格"),
    ("无图三臂共用同一", "无图三组共用同一"),
    ("C 组 9 臂", "C 组 9 个配置"),          # 组里套组会读不清，这里用「配置」
    ("D 组 3 项", "D 组 3 项"),
    ("| 臂 |", "| 组 |"),
    ("臂/列", "组/列"),
    ("主案臂", "主案组"),
    ("基线臂", "基线组"),
    ("同构臂", "同构组"),
    ("NLI 臂", "NLI 组"),
    ("F 臂", "F 组"),
    ("个臂", "个组"),
    ("2 臂", "2 组"),
    ("3 臂", "3 组"),
    ("8 臂", "8 组"),
    ("臂、seed", "组、seed"),
    ("主表八条臂", "主表八组"),
    ("主表八臂", "主表八组"),
    ("主表臂", "主表组"),
    ("对照臂", "对照组"),
    ("消融臂", "消融组"),
    ("边权臂", "边权组"),
    ("无图臂", "无图变体"),
    ("图臂", "有图组"),
    ("主臂", "主实验组"),
    ("两臂", "两组"),
    ("各臂", "各组"),
    ("同臂", "同组"),
    ("该臂", "该组"),
    ("每个臂", "每个组"),
    ("所有臂", "所有组"),
    ("臂间", "组间"),
    ("臂数", "组数"),
    ("臂名", "组名"),
    ("臂标签", "组标签"),
    ("臂与列", "组与列"),
    ("筛臂", "筛组"),
    ("八臂", "八组"),
    ("A1–A7 臂是两套", "A1–A7 这套编号是另一套"),
    ("行是臂", "行是组"),
    ("的臂", "的组"),
    ("臂的", "组的"),
    ("臂在", "组在"),
    ("臂报", "组报"),
    ("臂对比", "组对比"),
    ("臂里", "组里"),
]

SUSPECT = re.compile(r"组组|的[^，。；\n]{0,4}组的|组臂|臂组")


def main():
    apply = "--apply" in sys.argv
    for f in GEN_SCRIPTS + FILES:
        if not os.path.exists(f):
            print("缺文件:", f)
            continue
        t0 = io.open(f, encoding="utf-8").read()
        n_before = t0.count("臂")
        t = t0
        for a, b in SUBS:
            t = t.replace(a, b)
        left = [m.group() for m in re.finditer(r".{0,8}臂.{0,8}", t)]
        sus = [m.group() for m in SUSPECT.finditer(t)]
        print("== %s：原 %d 处 → 替换后残留 %d 处" % (f, n_before, t.count("臂")))
        if left:
            print("   残留上下文：", left[:12])
        if sus:
            print("   !! 可疑叠字：", sus[:12])
        if apply and t != t0:
            io.open(f, "w", encoding="utf-8", newline="\n").write(t)
    print("\n%s" % ("已写入。" if apply else "（预演模式，未写文件；加 --apply 才写入）"))


if __name__ == "__main__":
    main()
