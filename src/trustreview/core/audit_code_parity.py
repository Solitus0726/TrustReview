# Code integrity audit (local vs server): whether every .py / ops script on the server has a content-identical copy in the git working tree.
# Purpose: answer "can a reviewer reproduce this from the code" by checking that every executable on the server has an identical copy in the repository.
# Then any run can be reproduced from the repo + dataset CSV.
# Usage (local, working dir /workspace/trustreview):
#   python "Full Experiments/code/audit_code_parity.py"

import hashlib
import io
import os

ROOT = r"/workspace/trustreview"
SERVER_HASHES = os.path.join(ROOT, "Full Experiments", "results", "server_code_hashes.txt")
SERVER_OPS = os.path.join(ROOT, "Full Experiments", "results", "server_ops_scripts.txt")
LOCAL_DIRS = [os.path.join(ROOT, "Full Experiments", "code"),
              os.path.join(ROOT, 'Initial submission', "Small-Sample Experiments", "code")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def local_index():
    # Server paths look like "model/MECCH.py" and "main.py"; locally, look for files with the same name under code/ by relative path.
    idx = {}
    for base in LOCAL_DIRS:
        for root, dirs, names in os.walk(base):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for name in names:
                if not name.endswith((".py", ".json", ".sh")):
                    continue
                full = os.path.join(root, name)
                rel = os.path.relpath(full, base).replace("\\", "/")
                idx.setdefault(rel, []).append((full, sha256(full)))
    return idx


def main():
    idx = local_index()
    lines = [l.rstrip("\n") for l in io.open(SERVER_HASHES, encoding="utf-8") if l.strip()]
    missing, mismatch, ok = [], [], []
    for line in lines:
        h, rel = line.split(None, 1)
        rel = rel.strip()
        cands = idx.get(rel, [])
        if not cands:
            missing.append(rel)
            continue
        if any(hh == h for _, hh in cands):
            ok.append(rel)
        else:
            mismatch.append((rel, h[:12], [(p, hh[:12]) for p, hh in cands]))
    print('=== .py code audit (%d files on server) ===' % len(lines))
    print('  content identical: %d' % len(ok))
    print('  Only on server, no same-name file in repository: %d %s' % (len(missing), missing if missing else ""))
    print('  Same name but different content: %d' % len(mismatch))
    for rel, h, cands in mismatch:
        print('     %-28s server %s | local %s' % (rel, h, cands))

    ops = [l.strip() for l in io.open(SERVER_OPS, encoding="utf-8") if l.strip()]
    local_ops = set()
    for base in [os.path.join(ROOT, "Full Experiments", "ops")]:
        for name in os.listdir(base):
            local_ops.add(name)
    ops_missing = [x for x in ops if x not in local_ops]
    print()
    print('=== ops batch script audit (%d on server) ===' % len(ops))
    print('  already in repository: %d' % (len(ops) - len(ops_missing)))
    print('  Only on server: %d %s' % (len(ops_missing), ops_missing if ops_missing else ""))


if __name__ == "__main__":
    main()
