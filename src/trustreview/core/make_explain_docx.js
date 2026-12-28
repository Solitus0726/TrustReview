// Convert "experiment_notes.md" to Word (.docx). Layout is up to us: Microsoft YaHei throughout, all black text, A4, light gray table header background, spoken-script sentences with a gray bar on the left.
//
// Run (from repository root):
//   $env:NODE_PATH = (npm root -g); node "Full Experiments/code/make_explain_docx.js"
// Depends on the globally installed docx package (npm i -g docx), so NODE_PATH must be set first.
//
// Input: initial_submission/full_revision_experiments/experiment_notes.md
// Output: initial_submission/full_revision_experiments/experiment_notes.docx

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  AlignmentType, LevelFormat, HeadingLevel, BorderStyle, WidthType,
  ShadingType, VerticalAlign, Footer, PageNumber,
} = require("docx");

const SRC = path.join("initial submission", "complete improved experiments", "experiment walkthrough.md");
const OUT = path.join("initial submission", "complete improved experiments", "experiment walkthrough.docx");

const FONT = { ascii: "Microsoft YaHei", eastAsia: "Microsoft YaHei", hAnsi: "Microsoft YaHei", cs: "Microsoft YaHei" };
const BLACK = "000000";

// A4 portrait, 2 cm left and right margins (1134 DXA = 2cm), body width = 11906 - 2*1134
const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1134;
const CONTENT_W = PAGE_W - MARGIN * 2;

const md = fs.readFileSync(SRC, "utf8").replace(/\r\n/g, "\n").split("\n");

// Count Chinese characters as 2 character widths, used to allocate table column widths
function width(s) {
  let w = 0;
  for (const ch of s.replace(/\*\*/g, "").replace(/`/g, "")) {
    w += /[\u2E80-\u9FFF\uFF00-\uFFEF\u3000-\u303F]/.test(ch) ? 2 : 1;
  }
  return w;
}

// Inline parsing: **bold**, `code` (strip backticks and set as normal body text, no background color)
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

const BODY = { font: FONT, size: 21 };            // 10.5 pt (size 5)
const paraOpts = { spacing: { line: 320, before: 40, after: 100 } };

const children = [];
const numbering = { config: [] };
let numSeq = 0;          // each ordered list gets its own reference so numbering restarts at 1
let inNumbered = false;  // tracks whether a new ordered list must be started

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

// Tables keep only thin black borders, no header background (user request: only text and tables, no background)
const cellBorder = { style: BorderStyle.SINGLE, size: 4, color: BLACK };
const cellBorders = { top: cellBorder, bottom: cellBorder, left: cellBorder, right: cellBorder };

function makeTable(rows) {
  const head = rows[0];
  const cols = head.length;
  // Column widths allocated by content length: take the longest content in each column across the table, then scale proportionally, minimum 640 DXA
  const weights = [];
  for (let c = 0; c < cols; c++) {
    weights.push(Math.max(6, Math.max(...rows.map((r) => width(r[c] || "")))));
  }
  const total = weights.reduce((a, b) => a + b, 0);
  let widths = weights.map((w) => Math.max(640, Math.round((CONTENT_W * w) / total)));
  // Adjust to exactly match the body width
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

  // Table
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

  // Separator: no line drawn, only a small paragraph spacing (user requested removing the horizontal line)
  if (/^-{3,}$/.test(s)) {
    children.push(new Paragraph({ spacing: { before: 60, after: 60 }, children: [] }));
    inNumbered = false;
    i++;
    continue;
  }

  // Heading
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

  // Spoken script / quote block: indent only, no background color and no vertical bar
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

  // Ordered list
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

  // Unordered list (two levels)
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

  // Normal paragraph: merge consecutive body lines into one paragraph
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
  title: "Experiment walkthrough: current method, ablation experiments, hyperparameter experiments",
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
    // docx-js built-in Heading4/5/6 use Word's default blue, and Hyperlink is blue; change both to black,
    // so that the entire styles.xml package has only one text color, 000000 (the review script checks this).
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
            new TextRun({ font: FONT, size: 18, color: BLACK, text: "Page " }),
            new TextRun({ font: FONT, size: 18, color: BLACK, children: [PageNumber.CURRENT] }),
            new TextRun({ font: FONT, size: 18, color: BLACK, text: " page" }),
          ],
        })],
      }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log("Wrote " + OUT + " (" + buf.length + " bytes, " + children.length + " blocks)");
  // Step 2: normalize the default blue text color of docx-js built-in styles to black (otherwise Heading4-6 / Hyperlink remain blue)
  const { execFileSync } = require("child_process");
  execFileSync("D:\\Python\\python.exe",
    [path.join("Full Experiments", "code", "fix_docx_allblack.py"), OUT],
    { stdio: "inherit" });
});
