# Extract the "line number -> body text" mapping from paper PDFs: the submission version has a column of line numbers on the left of each page (x≈28), and body text starts at x≥50.
# Output JSON, for the T7.3 assertion checklist to cite the original paper locations.
# Usage: D:\Python\python.exe "Full Experiments\code\extract_paper_lines.py"

import json
import os

import fitz

PDF = os.path.join('Initial submission', 'Raw data', "Fake_review_detection-6.pdf")
OUT = os.path.join("Full Experiments", "results", "t73_paper_lines.json")


def main():
    doc = fitz.open(PDF)
    lines = {}
    for pno, page in enumerate(doc, 1):
        words = page.get_text("words")
        nums, body = [], []
        for w in words:
            (x0, y0, x1, y1, txt) = w[0], w[1], w[2], w[3], w[4]
            if x0 < 45 and txt.strip().isdigit() and len(txt.strip()) <= 4:
                nums.append((float(txt), (y0 + y1) / 2))
            elif x0 > page.rect.width - 45 and txt.strip().isdigit():
                continue  # There is also a line-number column on the right; it is not body text
            elif x0 >= 50:
                body.append((y0, y1, x0, txt))
        # Body text is grouped into rows by y; for two-column layouts, split by column first, otherwise left and right columns merge into one row.
        mid = page.rect.width / 2
        for col in (0, 1):
            colw = [t for t in body if (t[2] < mid) == (col == 0)]
            colw.sort(key=lambda t: (round(t[0], 1), t[2]))
            rows, cur, cy = [], [], None
            for y0, y1, x0, txt in colw:
                yc = (y0 + y1) / 2
                if cy is None or abs(yc - cy) <= 4.0:
                    cur.append((x0, txt))
                    cy = yc if cy is None else (cy + yc) / 2
                else:
                    rows.append((cy, " ".join(t for _, t in sorted(cur))))
                    cur, cy = [(x0, txt)], yc
            if cur:
                rows.append((cy, " ".join(t for _, t in sorted(cur))))
            for yc, text in rows:
                if not nums:
                    continue
                n, _ = min(nums, key=lambda t: abs(t[1] - yc))
                key = int(n)
                lines.setdefault(key, []).append({"page": pno, "col": col + 1, "text": text})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(lines, fh, ensure_ascii=False, indent=1)
    print('line numbers %d entries, range %d–%d' % (len(lines), min(lines), max(lines)))
    for k in sorted(lines)[:3]:
        print(k, "|", lines[k][0]["text"][:90])


if __name__ == "__main__":
    main()
