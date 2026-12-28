# Verify "experiment_notes.docx": whether all fonts are Microsoft YaHei, all text color is black, and tables and body text match the markdown.
# Usage: run from the repository root: D:\Python\python.exe "Full Experiments/code/verify_explain_docx.py"
import html
import io
import re
import sys
import zipfile

MD = 'initial_submission/full_revision_experiments/experiment_notes.md'
DX = 'initial_submission/full_revision_experiments/experiment_notes.docx'
FONT = 'Microsoft YaHei'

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

# 1. Fonts: all four attributes of every rFonts must be the font we specified
attrs = re.findall(r"<w:rFonts([^/>]*)/?>", both)
fonts = set()
for a in attrs:
    fonts.update(re.findall(r'w:(?:ascii|eastAsia|hAnsi|cs)="([^"]+)"', a))
chk('Font value can only be "%s"' % FONT, fonts == {FONT}, 'actual: %s' % sorted(fonts))

# 2. Color: every w:color in docs must be black, and theme colors must not be referenced (this is where Word's default heading blue comes from)
colors = set(re.findall(r'<w:color w:val="([^"]+)"', both))
chk('Font color can only be black 000000', colors <= {"000000", "auto"}, 'actual: %s' % sorted(colors))
chk('No theme color references (w:themeColor / w:themeFill)',
    "w:themeColor" not in both and "w:themeFill" not in both)

# 2b. Layout: text and tables only, no horizontal rules or backgrounds (user requirement)
chk('No paragraph borders/horizontal lines (w:pBdr)', "<w:pBdr" not in doc and "<w:pBdr" not in sty)
chk('No shading/background (w:shd)', "<w:shd" not in doc and "<w:shd" not in sty)

# 3. Table structure matches the markdown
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
# number of rows/columns of each table in the docx
xml_tables = re.findall(r"<w:tbl>.*?</w:tbl>", doc, re.S)
dx_shape = []
for tb in xml_tables:
    rows = re.findall(r"<w:tr[ >].*?</w:tr>", tb, re.S)
    cols = [len(re.findall(r"<w:tc>", r)) for r in rows]
    dx_shape.append((len(rows), cols))
md_shape = [(len(t), [len(r) for r in t]) for t in mt]
chk('Table counts match', len(dx_shape) == len(md_shape), 'docx %d images / md %d images' % (len(dx_shape), len(md_shape)))
chk('The row and column counts of each table match the markdown', dx_shape == md_shape,
    'Inconsistent places: %s' % [(i, dx_shape[i], md_shape[i]) for i in range(min(len(dx_shape), len(md_shape)))
                    if dx_shape[i] != md_shape[i]][:3])

# 4. Body coverage: the visible text of every non-empty markdown line must be found in the docx text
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
        # Inline code and bold markers are stripped, so compare directly against the original text
        if piece not in dx_text:
            missing.append(piece[:40])
chk('every line of text in markdown is in the docx', not missing,
    'Missing %d places: %s' % (len(missing), missing[:5]))

# 5. Structure counts
chk('The footer has a page number field', "PAGE" in z.read("word/footer1.xml").decode("utf-8")
    if "word/footer1.xml" in z.namelist() else False)

print("""
FAIL total %d items""" % bad)
sys.exit(1 if bad else 0)
