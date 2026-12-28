# P6 中性核对：用 `--side_json`（喂主口径侧别）建出的图，必须与主图**逐项一致**。
# 这是 P6 全部结论的前提——若这个机制本身会改变图或划分，后面 5 折 / 来源分组 / 配对 OOF 的对比就都不成立。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python p6_sidecheck.py --a data/all_2type_paper --b data/p6_maincheck

import argparse
import hashlib
import json

import dgl
import numpy as np


def digest(a):
    # 内容摘要（不用文件哈希——dgl.save_graphs 的字节流随平台/版本变）
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def load(path):
    glist, _ = dgl.load_graphs(path + "/graph.bin")
    g = glist[0]
    with open(path + "/meta.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    return g, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="data/all_2type_paper", help="基准图（主图）")
    ap.add_argument("--b", default="data/p6_maincheck", help="用 --side_json 重建的图")
    args = ap.parse_args()

    ga, ma = load(args.a)
    gb, mb = load(args.b)
    ok = True
    print("=== 规模与边 ===")
    for k in ("ntypes", "etypes"):
        same = ma[k] == mb[k]
        ok = ok and same
        print("  %-8s %s" % (k, "一致" if same else "**不一致** %s vs %s" % (ma[k], mb[k])))
    for k in ("num_papers", "num_reviews", "num_edges"):
        same = ma[k] == mb[k]
        ok = ok and same
        print("  %-12s %s" % (k, "一致" if same else "**不一致** %s vs %s" % (ma[k], mb[k])))

    print("=== 逐节点字段 ===")
    for nt in ga.ntypes:
        for fld in ("label", "row_id", "y"):
            if fld in ga.nodes[nt].data and fld in gb.nodes[nt].data:
                da, db = ga.nodes[nt].data[fld].numpy(), gb.nodes[nt].data[fld].numpy()
                same = np.array_equal(da, db)
                ok = ok and same
                print("  %-8s.%-8s %s（%s）" % (nt, fld, "一致" if same else "**不一致**", digest(da)))
    for nm in ("train", "val", "test"):
        fld = "%s_mask" % nm
        if fld in ga.nodes["review"].data and fld in gb.nodes["review"].data:
            da = ga.nodes["review"].data[fld].numpy().astype(bool)
            db = gb.nodes["review"].data[fld].numpy().astype(bool)
            same = np.array_equal(da, db)
            ok = ok and same
            n = int(da.sum())
            print("  review.%-12s %s（正例 %d）%s" % (fld, "一致" if same else "**不一致**",
                                                    n, "" if same else "b 侧 %d" % int(db.sum())))
        else:
            print("  review.%-12s 字段缺失（a 有=%s, b 有=%s）"
                  % (fld, fld in ga.nodes["review"].data, fld in gb.nodes["review"].data))
            ok = False

    print("=== 特征 ===")
    for nt in ga.ntypes:
        if "feat" in ga.nodes[nt].data and "feat" in gb.nodes[nt].data:
            da = ga.nodes[nt].data["feat"].numpy()
            db = gb.nodes[nt].data["feat"].numpy()
            same = da.shape == db.shape and np.allclose(da, db, atol=0, rtol=0)
            ok = ok and same
            print("  %-8s.feat shape %s vs %s | 摘要 %s vs %s | %s"
                  % (nt, da.shape, db.shape, digest(da), digest(db), "一致" if same else "**不一致**"))

    print("=== 划分清单 ===")
    sa, sb = ma.get("split_manifest", {}), mb.get("split_manifest", {})
    for k in ("train_papers", "val_papers", "test_papers"):
        va, vb = sa.get(k), sb.get(k)
        # 只比**集合**：主图的清单来自 rng.permutation（乱序），side_json 是按 sorted 遍历，
        # 顺序不同不影响任何东西——真正决定图的是三侧掩码，上面已逐位比对过。
        same = set(va or []) == set(vb or [])
        ok = ok and same
        order_same = (va or []) == (vb or [])
        print("  %-14s 集合%s（%d 篇）｜顺序%s"
              % (k, "一致" if same else "**不一致**", len(va or []),
                 "相同" if order_same else "不同（不影响，掩码已逐位一致）"))

    print()
    print("中性核对结论：%s" % ("**通过**——--side_json 机制不改变图与划分 ✅" if ok else "**未通过** ❌"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
