# 代码完整性审计（本地 vs 服务器）：服务器上每个 .py / ops 脚本，在 git 工作区里是否都有内容相同的副本。
# 用途：回答"审稿人拿到代码能不能复现"——只要服务器上的执行体都能在仓库里找到同样内容的那一份，
# 那么任何 run 都可以从仓库 + 数据集 CSV 重跑出来。
# 用法（本机，工作目录 /workspace/trustreview）：
#   python "Full Experiments/code/audit_code_parity.py"

import hashlib
import io
import os

ROOT = r"/workspace/trustreview"
SERVER_HASHES = os.path.join(ROOT, "Full Experiments", "results", "server_code_hashes.txt")
SERVER_OPS = os.path.join(ROOT, "Full Experiments", "results", "server_ops_scripts.txt")
LOCAL_DIRS = [os.path.join(ROOT, "Full Experiments", "code"),
              os.path.join(ROOT, "初次投稿", "Small-Sample Experiments", "code")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def local_index():
    # 服务器上的路径形如 "model/MECCH.py"、"main.py"；本地按相对路径在 code/ 下找同名文件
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
    print("=== .py 代码审计（服务器 %d 个文件）===" % len(lines))
    print("  内容一致：%d" % len(ok))
    print("  只在服务器、仓库里没有同名文件：%d %s" % (len(missing), missing if missing else ""))
    print("  同名但内容不同：%d" % len(mismatch))
    for rel, h, cands in mismatch:
        print("     %-28s 服务器 %s | 本地 %s" % (rel, h, cands))

    ops = [l.strip() for l in io.open(SERVER_OPS, encoding="utf-8") if l.strip()]
    local_ops = set()
    for base in [os.path.join(ROOT, "Full Experiments", "ops")]:
        for name in os.listdir(base):
            local_ops.add(name)
    ops_missing = [x for x in ops if x not in local_ops]
    print()
    print("=== ops 批次脚本审计（服务器 %d 个）===" % len(ops))
    print("  仓库里已入库：%d" % (len(ops) - len(ops_missing)))
    print("  只在服务器：%d %s" % (len(ops_missing), ops_missing if ops_missing else ""))


if __name__ == "__main__":
    main()
