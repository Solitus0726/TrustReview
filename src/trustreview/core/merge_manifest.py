# 把批量拉取产生的局部 manifest 合并回完整清单。
# 批量工具（srv_pull_tree.py）每次只覆盖自己那棵子树的 manifest，必须合并，否则清单会缺掉其它子树。
# 用法：python merge_manifest.py <完整清单> <局部清单> <子树的相对前缀>

import sys


def read(path):
    head, rows = None, []
    for ln in open(path, encoding="utf-8"):
        ln = ln.rstrip("\n")
        if ln.startswith("rel_path\t"):
            head = ln
            continue
        rows.append(ln)
    return head, rows


def main():
    full, part, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
    h1, r1 = read(full)
    h2, r2 = read(part)
    if h1 != h2:
        raise SystemExit("表头不一致：\n  完整=%r\n  局部=%r" % (h1, h2))
    kept = [r for r in r1 if not r.split("\t")[0].startswith(prefix)]
    added = [r for r in r2 if r.split("\t")[0].startswith(prefix)]
    removed = len(r1) - len(kept)
    out = kept + added
    with open(full, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(h1 + "\n")
        for r in out:
            fh.write(r + "\n")
    print("原有 %d 行；替换掉前缀 %s 的 %d 行；写入 %d 行（净增 %d）"
          % (len(r1), prefix, removed, len(out), len(out) - len(r1)))


if __name__ == "__main__":
    main()
