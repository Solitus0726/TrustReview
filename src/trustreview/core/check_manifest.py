# 只读：清单最终核对
import os

MAN = os.path.join("..", "results", "server_archive_manifest.tsv")
rows = [l.rstrip("\n") for l in open(MAN, encoding="utf-8") if not l.startswith("rel_path")]
files, links, other = [], 0, 0
for r in rows:
    p = r.split("\t")
    if r.startswith("symlink"):
        links += 1
    elif len(p) >= 4:
        files.append(p)
    else:
        other += 1
ok = sum(1 for p in files if p[3] == "ok")
mis = [p[0] for p in files if p[3] == "MISMATCH"]
tot = 0
for p in files:
    try:
        tot += int(p[1])
    except ValueError:
        pass
print("文件行 %d 条 | 校验 ok %d | MISMATCH %d" % (len(files), ok, len(mis)))
if mis:
    print("  未通过：%s" % mis)
print("合计 %.1f MB" % (tot / 1048576.0))
print("symlink 行 %d 条；异常行 %d 条" % (links, other))
