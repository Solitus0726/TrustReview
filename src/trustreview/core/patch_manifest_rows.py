# Update the two log lines for completed reruns in the manifest to the latest hash and ok (keep the other lines unchanged)
import hashlib
import os

MAN = r"/workspace/trustreview\Full Experiments\results\server_archive_manifest.tsv"
ARC = r"/workspace/trustreview\Full Experiments\server_archive"
TARGETS = ["logs/p3/restore_t13_M0_s1.log", "logs/p3/restore_t13_M1_s1.log",
           "logs/p3/t13_restore.log"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


lines = open(MAN, encoding="utf-8").read().splitlines()
out = []
changed = 0
for ln in lines:
    parts = ln.split("\t")
    if len(parts) >= 5 and parts[0] in TARGETS:
        lp = os.path.join(ARC, "trustreview", *parts[0].split("/"))
        new_hash = sha256(lp)
        new_size = os.path.getsize(lp)
        parts[1] = str(new_size)
        parts[2] = new_hash
        parts[3] = "ok"
        ln = "\t".join(parts)
        changed += 1
    out.append(ln)
open(MAN, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print('Updated rows: %d' % changed)

# Recheck: rows still not ok
rest = [l for l in out if l.count("\t") >= 4 and l.split("\t")[3] == "MISMATCH"]
print('Rows still marked MISMATCH: %d' % len(rest))
for r in rest:
    print("  " + r.split("\t")[0])
