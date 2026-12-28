# 把 docx 里所有样式与正文的字色统一成黑色 000000。
# 为什么需要：docx-js 自带的 Heading4/5/6 与 Hyperlink 样式是 Word 默认的蓝（2E74B5 / 1F4D78 / 0563C1），
# 用 API 覆盖不掉（会写出重复 styleId），所以生成后做一次归一化，保证整包只有一种字色。
# 用法：D:\Python\python.exe "Full Experiments/code/fix_docx_allblack.py" "初次投稿/完整改进实验/实验讲解.docx"
import re
import sys
import zipfile

path = sys.argv[1] if len(sys.argv) > 1 else "初次投稿/完整改进实验/实验讲解.docx"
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
    # 去掉重复的 styleId 定义（docx-js 会同时写自带样式与我们覆盖的同名样式）
    if name == "word/styles.xml":
        seen, out, pos = set(), [], 0
        for m in re.finditer(r'<w:style [^>]*w:styleId="([^"]+)"[^>]*>.*?</w:style>', new, re.S):
            sid = m.group(1)
            out.append(new[pos:m.start()])
            if sid in seen:
                pass          # 丢掉后来的重复定义（保留第一份，也就是 docx-js 自带的那份）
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
print("字色归一化完成：%s（改动 %s）" % (path, ", ".join(sorted(changed)) or "无"))
