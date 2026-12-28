# 核对 --ratios 默认值的行为中性：新建的图与现有主图 all_2type_paper 必须在划分上逐项一致。
# 用法（工作目录 ~/trustreview/proj）：python check_ratios.py <新图目录> <参照图目录>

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
    print("对比字段: %s" % ", ".join(keys))
    if bad:
        print("不一致字段: %s" % bad)
        for k in bad:
            print("  [%s] 新=%r" % (k, str(a.get(k))[:200]))
            print("  [%s] 旧=%r" % (k, str(b.get(k))[:200]))
    else:
        print("划分与节点映射逐项一致")
    ra = a.get("ratios")
    print("新图 ratios=%r（旧图无此字段，默认即 0.70,0.15,0.15）" % (ra,))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
