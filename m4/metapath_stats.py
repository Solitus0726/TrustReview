# 统计一份图在给定跳数下的元路径模板数（按终点节点类型），用于核对"合并成两类节点后模板从 16 降到 1"这类结构性差异。
# 只枚举元路径，不构造可达图，秒级返回。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python metapath_stats.py --dataset small400 --max_mp_length 4

import argparse
import json
from pathlib import Path

import dgl

from utils import get_all_metapaths, metapath_dict2list, select_metapaths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--max_mp_length", type=int, default=4)
    args = ap.parse_args()

    glist, _ = dgl.load_graphs(str(Path("data") / args.dataset / "graph.bin"))
    g = glist[0]

    all_dict = get_all_metapaths(g, max_length=args.max_mp_length)
    all_list = metapath_dict2list(all_dict)
    selected = select_metapaths(all_list, length=args.max_mp_length)

    out = {
        "dataset": args.dataset,
        "ntypes": list(g.ntypes),
        "etypes": [str(e) for e in g.canonical_etypes],
        "num_nodes": {nt: int(g.num_nodes(nt)) for nt in g.ntypes},
        "max_mp_length": args.max_mp_length,
        "num_metapaths_all_lengths": len(all_list),
        "num_metapaths_max_length": sum(len(v) for v in selected.values()),
        "selected_per_dst_type": {k: len(v) for k, v in selected.items()},
        "selected": {k: sorted(v) for k, v in selected.items()},
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
