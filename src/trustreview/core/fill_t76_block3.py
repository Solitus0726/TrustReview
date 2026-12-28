# 把 T7.6 块三（注意力聚合）的结果填进《实验结果.md》的 7.3 节。
# 数据来源：Full Experiments/results/t76_result.json 的 blocks.t76_attn。
# 用法：在仓库根目录执行  D:\Python\python.exe "Full Experiments\code\fill_t76_block3.py"
import io
import json
import os

R = os.path.join("Full Experiments", "results")
DOC = os.path.join("初次投稿", "完整改进实验", "实验结果.md")

with io.open(os.path.join(R, "t76_result.json"), encoding="utf-8") as fh:
    d = json.load(fh)
b = d["blocks"].get("t76_attn")
if not b:
    raise SystemExit("t76_result.json 里没有 t76_attn（块三还没跑完？）")

def fm(v):
    # 负数统一用全角减号 U+2212（文档全篇的约定；ASCII 连字符在中文正文里看着像破折号）
    return ("%+.4f" % v).replace("-", "\u2212")


rows = []
for x in b["per_seed"]:
    # 不写 run 目录号：这份文档要给项目组，目录号她读不懂（内部编号一律不进对外文档）
    rows.append("| seed %d | %.4f | %.4f | %s |"
                % (x["seed"], x["auroc_base"], x["auroc_var"], fm(x["delta"])))
delta = b["delta_mean"]
lo, hi = b["ci95_by_paper"]
verdict = b["verdict_vs_equiv"]

NEW = """### 7.3 注意力聚合

把元路径的聚合方式由均值池化改为注意力池化（`--context_encoder attention`），3 个种子，与基准同 seed 配对：

| seed | 均值池化（基准） | 注意力池化 | Δ |
|---|---|---|---|
%s

聚合方式换成注意力后，AUROC 配对差 **%s**，区间 **[%s, %s]**，判「%s」。

""" % ("\n".join(rows), fm(delta), fm(lo), fm(hi), verdict)

t = io.open(DOC, encoding="utf-8").read()
i = t.find("### 7.3 注意力聚合")
assert i >= 0, "没找到 7.3 节标题"
# 锚点必须找**下一个二级标题**，不能用 "---"：markdown 表格的分隔行 `|---|---|`
# 里也含 "---"，用它当锚点会把下一节的标题与表头一起切掉（踩过一次）。
j = t.find("\n## ", i + 1)
assert j > i, "没找到 7.3 之后的二级标题"
t = t[:i] + NEW + t[j + 1:]
io.open(DOC, "w", encoding="utf-8", newline="\n").write(t)
print("已把块三结果写入 7.3：Δ%+.4f [%+.4f, %+.4f] %s" % (delta, lo, hi, verdict))
