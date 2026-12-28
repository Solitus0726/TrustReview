# Set the font color of all styles and body text in the docx to black 000000.
# Why this is needed: docx-js's built-in Heading4/5/6 and Hyperlink styles use Word's default blues (2E74B5 / 1F4D78 / 0563C1),
# The API cannot override it (it writes duplicate styleId), so normalize once after generation to ensure the whole package has a single text color.
# Usage: D:\Python\python.exe "Full Experiments/code/fix_docx_allblack.py" "initial_submission/full_revision_experiments/experiment_notes.docx"
import re
import sys
import zipfile

path = sys.argv[1] if len(sys.argv) > 1 else 'initial_submission/full_revision_experiments/experiment_notes.docx'
BLACK = "000000"

zin = zipfile.ZipFile(path)
items = {n: zin.read(n) for n in zin.namelist()}
zin.close()

changed = {}
for name in ("word/styles.xml", "word/document.xml", "word/footer1.xml", "word/settings.xml"):
    if name not in items:
        continue
    text = items[name].decode("utf-8")
    new = re.sub(r'(<w:color w:val=")(?!%s")([0-9A-Fa-f]{6})(")' % BLACK,
                 r"\g<1>%s\g<3>" % BLACK, text)
    # Remove the duplicate styleId definition (docx-js writes both its built-in style and our override with the same name)
    if name == "word/styles.xml":
        seen, out, pos = set(), [], 0
        for m in re.finditer(r'<w:style [^>]*w:styleId="([^"]+)"[^>]*>.*?</w:style>', new, re.S):
            sid = m.group(1)
            out.append(new[pos:m.start()])
            if sid in seen:
                pass          # Drop the later duplicate definition (keep the first one, the one bundled with docx-js)
            else:
                seen.add(sid)
                out.append(m.group(0))
            pos = m.end()
        out.append(new[pos:])
        new = "".join(out)
    if new != text:
        items[name] = new.encode("utf-8")
        changed[name] = True

zout = zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED)
for n, data in items.items():
    zout.writestr(n, data)
zout.close()
print('Font color normalization complete: %s (changes %s)' % (path, ", ".join(sorted(changed)) or 'None'))
