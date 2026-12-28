# Verify that the --ratios default is behavior-neutral: the newly built graph must match the existing main graph all_2type_paper item by item on the split.
# Usage (working dir ~/trustreview/proj): python check_ratios.py <new figure dir> <reference figure dir>

import json
import os
import sys


def main():
    new_dir, ref_dir = sys.argv[1], sys.argv[2]
    a = json.load(open(os.path.join(new_dir, "meta.json"), encoding="utf-8"))
    b = json.load(open(os.path.join(ref_dir, "meta.json"), encoding="utf-8"))
    keys = ["num_papers", "num_reviews", "paper_ids", "review_row_ids", "split_manifest",
            "split_sizes", "label_counts", "num_edges"]
    bad = [k for k in keys if a.get(k) != b.get(k)]
    print('comparison field: %s' % ", ".join(keys))
    if bad:
        print('Inconsistent fields: %s' % bad)
        for k in bad:
            print('  [%s] new=%r' % (k, str(a.get(k))[:200]))
            print('  [%s] old=%r' % (k, str(b.get(k))[:200]))
    else:
        print('Split matches node mapping item by item')
    ra = a.get("ratios")
    print('New figure ratios=%r (old figure has no such field, default is 0.70,0.15,0.15)' % (ra,))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
