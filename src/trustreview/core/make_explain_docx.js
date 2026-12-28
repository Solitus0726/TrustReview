// 把《实验讲解.md》转成 Word（.docx）。排版自己定：全篇微软雅黑、全部黑色字、A4、表头浅灰底、口播句带左侧灰条。
//
// 运行（仓库根目录）：
//   $env:NODE_PATH = (npm root -g); node "Full Experiments/code/make_explain_docx.js"
// 依赖全局安装的 docx 包（npm i -g docx），所以要先设 NODE_PATH。
//
// 输入：初次投稿/完整改进实验/实验讲解.md
// 输出：初次投稿/完整改进实验/实验讲解.docx

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  AlignmentType, LevelFormat, HeadingLevel, BorderStyle, WidthType,
  ShadingType, VerticalAlign, Footer, PageNumber,
} = require("docx");

const SRC = path.join("初次投稿", "完整改进实验", "实验讲解.md");
const OUT = path.join("初次投稿", "完整改进实验", "实验讲解.docx");

const FONT = { ascii: "微软雅黑", eastAsia: "微软雅黑", hAnsi: "微软雅黑", cs: "微软雅黑" };
const BLACK = "000000";

// A4 纵向，左右各 2 厘米（1134 DXA = 2cm），正文宽度 = 11906 - 2*1134
const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1134;
const CONTENT_W = PAGE_W - MARGIN * 2;

const md = fs.readFileSync(SRC, "utf8").replace(/\r\n/g, "\n").split("\n");

// 中文按 2 个字宽算，用来给表格分列宽度
function width(s) {
  let w = 0;
  for (const ch of s.replace(/\*\*/g, "").replace(/`/g, "")) {
    w += /[\u2E80-\u9FFF\uFF00-\uFFEF\u3000-\u303F]/.test(ch) ? 2 : 1;
  }
  return w;
}

// 行内解析：**粗体**、`代码`（去掉反引号后按普通正文排，不加底色）
function runs(text, base = {}) {
  const out = [];
  const parts = String(text).split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  for (const p of parts) {
    if (!p) continue;
    if (p.startsWith("**") && p.endsWith("**")) {
      out.push(new TextRun({ ...base, text: p.slice(2, -2), bold: true, color: BLACK }));
    } else if (p.startsWith("`") && p.endsWith("`")) {
      out.push(new TextRun({ ...base, text: p.slice(1, -1), color: BLACK }));
    } else {
      out.push(new TextRun({ ...base, text: p, color: BLACK }));
    }
  }
  return out.length ? out : [new TextRun({ ...base, text: "", color: BLACK })];
}

const BODY = { font: FONT, size: 21 };            // 10.5 磅（五号）
const paraOpts = { spacing: { line: 320, before: 40, after: 100 } };

const children = [];
const numbering = { config: [] };
let numSeq = 0;          // 每个有序列表单独一个 reference，保证从 1 重新编号
let inNumbered = false;  // 用来判断是否要新开一个有序列表

numbering.config.push({
  reference: "bullets",
  levels: [
    { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 480, hanging: 240 } } } },
    { level: 1, format: LevelFormat.BULLET, text: "◦", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 960, hanging: 240 } } } },
  ],
});

function newNumRef() {
  const ref = "num" + (++numSeq);
  numbering.config.push({
    reference: ref,
    levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 480, hanging: 300 } } } }],
  });
  return ref;
}

// 表格只留细黑框线，表头不加底色（用户要求：只要文字和表格，不要背景）
const cellBorder = { style: BorderStyle.SINGLE, size: 4, color: BLACK };
const cellBorders = { top: cellBorder, bottom: cellBorder, left: cellBorder, right: cellBorder };

function makeTable(rows) {
  const head = rows[0];
  const cols = head.length;
  // 列宽按内容长度分配：每列取全表最长内容，再按比例缩放，最小 640 DXA
  const weights = [];
  for (let c = 0; c < cols; c++) {
    weights.push(Math.max(6, Math.max(...rows.map((r) => width(r[c] || "")))));
  }
  const total = weights.reduce((a, b) => a + b, 0);
  let widths = weights.map((w) => Math.max(640, Math.round((CONTENT_W * w) / total)));
  // 修正到正好等于正文宽度
  const diff = CONTENT_W - widths.reduce((a, b) => a + b, 0);
  widths[widths.length - 1] += diff;

  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((cells, ri) => new TableRow({
      tableHeader: ri === 0,
      children: cells.map((cell, ci) => new TableCell({
        borders: cellBorders,
        width: { size: widths[ci], type: WidthType.DXA },
        margins: { top: 60, bottom: 60, left: 110, right: 110 },
        verticalAlign: VerticalAlign.CENTER,
        children: [new Paragraph({
          spacing: { line: 260, before: 20, after: 20 },
          children: runs(cell, ri === 0 ? { font: FONT, size: 19, bold: true } : { font: FONT, size: 19 }),
        })],
      })),
    })),
  });
}

let i = 0;
while (i < md.length) {
  const line = md[i];
  const s = line.trim();

  if (!s) { i++; continue; }

  // 表格
  if (s.startsWith("|")) {
    const rows = [];
    while (i < md.length && md[i].trim().startsWith("|")) {
      const cells = md[i].trim().replace(/^\|/, "").replace(/\|$/, "")
        .split("|").map((c) => c.replace(/\\\|/g, "|").trim());
      if (!cells.every((c) => /^:?-{2,}:?$/.test(c))) rows.push(cells);
      i++;
    }
    children.push(makeTable(rows));
    children.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
    inNumbered = false;
    continue;
  }

  // 分隔线：不画线，只留一点段间距（用户要求去掉横线）
  if (/^-{3,}$/.test(s)) {
    children.push(new Paragraph({ spacing: { before: 60, after: 60 }, children: [] }));
    inNumbered = false;
    i++;
    continue;
  }

  // 标题
  let m;
  if ((m = s.match(/^(#{1,3})\s+(.*)$/))) {
    const lvl = m[1].length, text = m[2];
    if (lvl === 1) {
      children.push(new Paragraph({
        heading: HeadingLevel.HEADING_1,
        alignment: AlignmentType.CENTER,
        spacing: { before: 120, after: 240 },
        children: runs(text, { font: FONT, size: 36, bold: true }),
      }));
    } else if (lvl === 2) {
      children.push(new Paragraph({
        heading: HeadingLevel.HEADING_2,
        spacing: { before: 360, after: 160 },
        children: runs(text, { font: FONT, size: 28, bold: true }),
      }));
    } else {
      children.push(new Paragraph({
        heading: HeadingLevel.HEADING_3,
        spacing: { before: 260, after: 120 },
        children: runs(text, { font: FONT, size: 24, bold: true }),
      }));
    }
    inNumbered = false;
    i++;
    continue;
  }

  // 口播 / 引用块：只缩进，不加底色也不加竖线
  if (s.startsWith(">")) {
    const buf = [];
    while (i < md.length && md[i].trim().startsWith(">")) {
      buf.push(md[i].trim().replace(/^>\s?/, ""));
      i++;
    }
    children.push(new Paragraph({
      spacing: { line: 320, before: 120, after: 160 },
      indent: { left: 480 },
      children: runs(buf.join(""), BODY),
    }));
    inNumbered = false;
    continue;
  }

  // 有序列表
  if ((m = s.match(/^(\d+)\.\s+(.*)$/))) {
    if (!inNumbered) { numbering.current = newNumRef(); inNumbered = true; }
    children.push(new Paragraph({
      numbering: { reference: numbering.current, level: 0 },
      spacing: { line: 320, before: 30, after: 70 },
      children: runs(m[2], BODY),
    }));
    i++;
    continue;
  }

  // 无序列表（两级）
  if ((m = s.match(/^(\s*)-\s+(.*)$/))) {
    const lvl = m[1].length >= 2 ? 1 : 0;
    children.push(new Paragraph({
      numbering: { reference: "bullets", level: lvl },
      spacing: { line: 320, before: 30, after: 70 },
      children: runs(m[2], BODY),
    }));
    inNumbered = false;
    i++;
    continue;
  }

  // 普通段落：把连续的正文行并成一段
  const buf = [s];
  i++;
  while (i < md.length) {
    const t = md[i].trim();
    if (!t || t.startsWith("|") || t.startsWith("#") || t.startsWith(">") ||
        t.startsWith("- ") || /^\d+\.\s/.test(t) || /^-{3,}$/.test(t)) break;
    buf.push(t);
    i++;
  }
  children.push(new Paragraph({ ...paraOpts, children: runs(buf.join(""), BODY) }));
  inNumbered = false;
}

const doc = new Document({
  creator: "TrustReview",
  title: "实验讲解：现在的方法、消融实验、超参数实验",
  styles: {
    default: {
      document: { run: { font: FONT, size: 21, color: BLACK }, paragraph: { spacing: { line: 320 } } },
      heading1: { run: { font: FONT, size: 36, bold: true, color: BLACK } },
      heading2: { run: { font: FONT, size: 28, bold: true, color: BLACK } },
      heading3: { run: { font: FONT, size: 24, bold: true, color: BLACK } },
      heading4: { run: { font: FONT, size: 24, bold: true, color: BLACK } },
      heading5: { run: { font: FONT, size: 22, bold: true, color: BLACK } },
      heading6: { run: { font: FONT, size: 21, bold: true, color: BLACK } },
    },
    // docx-js 自带的 Heading4/5/6 是 Word 默认的蓝色、Hyperlink 是蓝色，一并改成黑色，
    // 这样整包 styles.xml 里只有 000000 一种字色（复核脚本会查这一条）。
    paragraphStyles: [
      { id: "Heading4", name: "Heading 4", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: FONT, color: BLACK },
        paragraph: { spacing: { before: 200, after: 100 }, outlineLevel: 3 } },
      { id: "Heading5", name: "Heading 5", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 22, bold: true, font: FONT, color: BLACK },
        paragraph: { spacing: { before: 180, after: 90 }, outlineLevel: 4 } },
      { id: "Heading6", name: "Heading 6", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 21, bold: true, font: FONT, color: BLACK },
        paragraph: { spacing: { before: 160, after: 80 }, outlineLevel: 5 } },
    ],
    characterStyles: [
      { id: "Hyperlink", name: "Hyperlink", basedOn: "DefaultParagraphFont",
        run: { color: BLACK, underline: { type: "single" } } },
    ],
  },
  numbering,
  sections: [{
    properties: {
      page: {
        size: { width: PAGE_W, height: PAGE_H },
        margin: { top: MARGIN, right: MARGIN, bottom: MARGIN, left: MARGIN },
      },
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [
            new TextRun({ font: FONT, size: 18, color: BLACK, text: "第 " }),
            new TextRun({ font: FONT, size: 18, color: BLACK, children: [PageNumber.CURRENT] }),
            new TextRun({ font: FONT, size: 18, color: BLACK, text: " 页" }),
          ],
        })],
      }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log("写出 " + OUT + "（" + buf.length + " 字节，" + children.length + " 个块）");
  // 第二步：把 docx-js 自带样式的默认蓝字色归一成黑色（否则 Heading4-6 / Hyperlink 仍是蓝的）
  const { execFileSync } = require("child_process");
  execFileSync("D:\\Python\\python.exe",
    [path.join("Full Experiments", "code", "fix_docx_allblack.py"), OUT],
    { stdio: "inherit" });
});
