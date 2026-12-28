# Merge the partial manifests produced by batch pulls back into the full manifest.
# The batch tool (srv_pull_tree.py) only overwrites the manifest for its own subtree each time, so it must be merged; otherwise the manifest loses the other subtrees.
# Usage: python merge_manifest.py <full manifest> <partial manifest> <relative prefix of subtree>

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
        raise SystemExit("""Header mismatch:
  full=%r
  partial=%r""" % (h1, h2))
    kept = [r for r in r1 if not r.split("\t")[0].startswith(prefix)]
    added = [r for r in r2 if r.split("\t")[0].startswith(prefix)]
    removed = len(r1) - len(kept)
    out = kept + added
    with open(full, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(h1 + "\n")
        for r in out:
            fh.write(r + "\n")
    print('Originally %d lines; replaced %d lines with prefix %s; wrote %d lines (net change %d)'
          % (len(r1), prefix, removed, len(out), len(out) - len(r1)))


if __name__ == "__main__":
    main()
