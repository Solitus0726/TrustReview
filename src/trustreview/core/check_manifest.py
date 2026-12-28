# Read-only: final checklist verification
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
print('File rows %d | check ok %d | MISMATCH %d' % (len(files), ok, len(mis)))
if mis:
    print('  Failed: %s' % mis)
print('Total %.1f MB' % (tot / 1048576.0))
print('symlink lines %d; abnormal lines %d' % (links, other))
