# 复核《实验讲解.docx》：字体是否全为微软雅黑、字色是否全黑、表格与正文是否与 markdown 一致。
# 用法：在仓库根目录执行  D:\Python\python.exe "Full Experiments/code/verify_explain_docx.py"
import html
import io
import re
import sys
import zipfile

MD = "初次投稿/完整改进实验/实验讲解.md"
DX = "初次投稿/完整改进实验/实验讲解.docx"
FONT = "微软雅黑"

bad = 0


def chk(name, ok, detail=""):
    global bad
    if not ok:
        bad += 1
    print("%-46s %s %s" % (name, "OK  " if ok else "FAIL", detail))


z = zipfile.ZipFile(DX)
doc = z.read("word/document.xml").decode("utf-8")
sty = z.read("word/styles.xml").decode("utf-8")
both = doc + sty

# 1. 字体：所有 rFonts 的四个属性都必须是我们指定的字体
attrs = re.findall(r"<w:rFonts([^/>]*)/?>", both)
fonts = set()
for a in attrs:
    fonts.update(re.findall(r'w:(?:ascii|eastAsia|hAnsi|cs)="([^"]+)"', a))
chk("字体取值只有「%s」" % FONT, fonts == {FONT}, "实际：%s" % sorted(fonts))

# 2. 颜色：docs 里出现的 w:color 必须全是黑；且不得引用主题色（Word 默认标题蓝就是这么来的）
colors = set(re.findall(r'<w:color w:val="([^"]+)"', both))
chk("字色只有黑色 000000", colors <= {"000000", "auto"}, "实际：%s" % sorted(colors))
chk("无主题色引用（w:themeColor / w:themeFill）",
    "w:themeColor" not in both and "w:themeFill" not in both)

# 2b. 版式：只要文字和表格，不要横线与背景（用户要求）
chk("无段落边框/横线（w:pBdr）", "<w:pBdr" not in doc and "<w:pBdr" not in sty)
chk("无底纹/背景（w:shd）", "<w:shd" not in doc and "<w:shd" not in sty)

# 3. 表格结构与 markdown 对齐
def md_tables():
    tables, cur = [], None
    for line in io.open(MD, encoding="utf-8").read().split("\n"):
        s = line.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            if cur is None:
                cur = []
                tables.append(cur)
            cur.append(cells)
        else:
            cur = None
    return tables


mt = md_tables()
# docx 里每个表格的行数/列数
xml_tables = re.findall(r"<w:tbl>.*?</w:tbl>", doc, re.S)
dx_shape = []
for tb in xml_tables:
    rows = re.findall(r"<w:tr[ >].*?</w:tr>", tb, re.S)
    cols = [len(re.findall(r"<w:tc>", r)) for r in rows]
    dx_shape.append((len(rows), cols))
md_shape = [(len(t), [len(r) for r in t]) for t in mt]
chk("表格数量一致", len(dx_shape) == len(md_shape), "docx %d 张 / md %d 张" % (len(dx_shape), len(md_shape)))
chk("每张表的行列数与 markdown 一致", dx_shape == md_shape,
    "不一致处：%s" % [(i, dx_shape[i], md_shape[i]) for i in range(min(len(dx_shape), len(md_shape)))
                    if dx_shape[i] != md_shape[i]][:3])

# 4. 正文覆盖：markdown 里每个非空行的可见文字都要能在 docx 文本里找到
def plain(s):
    s = re.sub(r"\*\*|`", "", s)
    s = re.sub(r"^[#>\-\s]+", "", s)
    s = re.sub(r"^\d+\.\s*", "", s)
    s = s.replace("|", "").strip()
    return s


dx_text = re.sub(r"<[^>]+>", "", doc)
dx_text = html.unescape(dx_text)
missing = []
for line in io.open(MD, encoding="utf-8").read().split("\n"):
    s = line.strip()
    if not s or re.fullmatch(r"-{3,}", s):
        continue
    for piece in [plain(x) for x in s.split("|")]:
        piece = piece.strip()
        if len(piece) < 4:
            continue
        # 行内代码与粗体已去掉标记，直接比原文
        if piece not in dx_text:
            missing.append(piece[:40])
chk("markdown 每行文字都在 docx 里", not missing,
    "缺失 %d 处：%s" % (len(missing), missing[:5]))

# 5. 结构计数
chk("页脚有页码域", "PAGE" in z.read("word/footer1.xml").decode("utf-8")
    if "word/footer1.xml" in z.namelist() else False)

print("\nFAIL 共 %d 项" % bad)
sys.exit(1 if bad else 0)
