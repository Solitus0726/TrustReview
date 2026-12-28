# claim 切分器规格（T1.6）：这是整个特征族的地基，规则写死在这里，两个实现在同一文件里给出。
#
# v1（主线，全项目默认；edge_weight.py 自 2026-09 起就是这一版）：
#   1) 按正则 (?<=[.!?])\s+ 切分（句末标点后跟空白）；
#   2) 去掉首尾空白；
#   3) 丢弃词数 < min_words 的片段（主案 min_words=5；论文侧段落 min_words=3）；
#   4) 若过滤后为空，整段文本作为一条（不产生空列表）；
#   5) **无长度上限**：不做截断，超长片段原样参与 TF-IDF。语义版（bge，max_seq_length=512 subword）
#      会静默截断超长片段，脚本给出 >400 词的片段占比供记录。
# v2（稳健性对照，不是主口径）：
#   1) 先把常见缩写里的句点替成等长占位符（et al. / e.g. / i.e. / Fig. / Eq. / Sec. / Tab. / vs. /
#      cf. / Dr. / Mr. / Ms. / No. / approx. / etc.），避免在缩写处误切；
#   2) 按 (?<=[.!?])\s+ 或换行符切开（评审常用换行分条，v1 不认换行）；
#   3) 其余同 v1（同一 min_words 过滤、同一空回退、同一无长度上限）。
# 判据：v1 与 v2 的边界重合率与下游 AUC 差在 results/T1.6-claim切分器规格.md 里报数；
# 只要下游 AUC 差不超过 ±0.01（等效界），就**以 v1 为准**（主线不动，v2 只作稳健性）。

import re

VERSION_DEFAULT = "v1"
SUPPORTED = ("v1", "v2")

SENT_SPLIT_V1 = re.compile(r"(?<=[.!?])\s+")
SENT_SPLIT_V2 = re.compile(r"(?<=[.!?])\s+|\n+")

# 缩写里的句点：只在词边界上匹配"缩写 + 句点"，替换时把句点换成等长占位符，保证偏移量与原文一致。
# 注意不能用变宽 lookbehind（Python 3.8 的 re 不支持），改成匹配整段再改末字符。
ABBREV = r"\b(?:et al|e\.g|i\.e|Fig|Eq|Sec|Tab|vs|cf|Dr|Mr|Ms|No|approx|etc|Ref|Vol|pp)\."
ABBREV_DOT = re.compile(ABBREV)
PLACEHOLDER = "\x01"


def piece_offsets(text, version=VERSION_DEFAULT):
    # 返回切分片段的 (start, end) 偏移（未做 min_words 过滤），偏移对原文有效
    s = str(text)
    if version == "v1":
        protected = s
        pat = SENT_SPLIT_V1
    elif version == "v2":
        protected = ABBREV_DOT.sub(lambda m: m.group(0)[:-1] + PLACEHOLDER, s)
        pat = SENT_SPLIT_V2
    else:
        raise ValueError("未知切分器版本：%s（支持 %s）" % (version, "/".join(SUPPORTED)))
    spans = []
    pos = 0
    for m in pat.finditer(protected):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(protected)))
    out = []
    for a, b in spans:
        seg = s[a:b]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg) - len(seg.rstrip())
        a2, b2 = a + lead, b - trail
        if b2 > a2:
            out.append((a2, b2))
    return out


def sentences(text, min_words=5, version=VERSION_DEFAULT):
    # 与 edge_weight.sentences 同语义：过滤后为空则整段回退为一条
    s = str(text)
    parts = [s[a:b] for a, b in piece_offsets(s, version) if len(s[a:b].split()) >= min_words]
    return parts if parts else [s]


def offset_overlap(offsets_a, offsets_b, tol=1):
    # 边界（片段起点）重合率：A、B 的起点集合按 ±tol 字符匹配，返回 (matched, jaccard)
    a = sorted(o[0] for o in offsets_a)
    b = sorted(o[0] for o in offsets_b)
    used = [False] * len(b)
    matched = 0
    j = 0
    for x in a:
        while j < len(b) and b[j] < x - tol:
            j += 1
        k = j
        while k < len(b) and b[k] <= x + tol:
            if not used[k]:
                used[k] = True
                matched += 1
                break
            k += 1
    union = len(a) + len(b) - matched
    return matched, (matched / union if union else 1.0)


def spec_text():
    return __doc__
