# P6 neutral check: the graph built with `--side_json` (fed the main-protocol side assignment) must match the main graph item by item.
# This is the premise for all P6 conclusions: if this mechanism itself changes the graph or the split, the later 5-fold / source-grouping / paired OOF comparisons do not hold.
# Usage (server, working dir ~/trustreview/proj):
#   python p6_sidecheck.py --a data/all_2type_paper --b data/p6_maincheck

import argparse
import hashlib
import json

import dgl
import numpy as np


def digest(a):
    # Content digest (not a file hash, since the dgl.save_graphs byte stream varies by platform/version)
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
    ap.add_argument("--a", default="data/all_2type_paper", help='Baseline figure (main figure)')
    ap.add_argument("--b", default="data/p6_maincheck", help='graph rebuilt with --side_json')
    args = ap.parse_args()

    ga, ma = load(args.a)
    gb, mb = load(args.b)
    ok = True
    print('=== Scale and edges ===')
    for k in ("ntypes", "etypes"):
        same = ma[k] == mb[k]
        ok = ok and same
        print("  %-8s %s" % (k, 'Consistent' if same else '**Inconsistent** %s vs %s' % (ma[k], mb[k])))
    for k in ("num_papers", "num_reviews", "num_edges"):
        same = ma[k] == mb[k]
        ok = ok and same
        print("  %-12s %s" % (k, 'Consistent' if same else '**Inconsistent** %s vs %s' % (ma[k], mb[k])))

    print('=== Per-node fields ===')
    for nt in ga.ntypes:
        for fld in ("label", "row_id", "y"):
            if fld in ga.nodes[nt].data and fld in gb.nodes[nt].data:
                da, db = ga.nodes[nt].data[fld].numpy(), gb.nodes[nt].data[fld].numpy()
                same = np.array_equal(da, db)
                ok = ok and same
                print('  %-8s.%-8s %s(%s)' % (nt, fld, 'Consistent' if same else '**Inconsistent**', digest(da)))
    for nm in ("train", "val", "test"):
        fld = "%s_mask" % nm
        if fld in ga.nodes["review"].data and fld in gb.nodes["review"].data:
            da = ga.nodes["review"].data[fld].numpy().astype(bool)
            db = gb.nodes["review"].data[fld].numpy().astype(bool)
            same = np.array_equal(da, db)
            ok = ok and same
            n = int(da.sum())
            print('  review.%-12s %s (positive examples %d)%s' % (fld, 'Consistent' if same else '**Inconsistent**',
                                                    n, "" if same else 'b side %d' % int(db.sum())))
        else:
            print('  review.%-12s field missing (a has=%s, b has=%s)'
                  % (fld, fld in ga.nodes["review"].data, fld in gb.nodes["review"].data))
            ok = False

    print('=== Features ===')
    for nt in ga.ntypes:
        if "feat" in ga.nodes[nt].data and "feat" in gb.nodes[nt].data:
            da = ga.nodes[nt].data["feat"].numpy()
            db = gb.nodes[nt].data["feat"].numpy()
            same = da.shape == db.shape and np.allclose(da, db, atol=0, rtol=0)
            ok = ok and same
            print('  %-8s.feat shape %s vs %s | summary %s vs %s | %s'
                  % (nt, da.shape, db.shape, digest(da), digest(db), 'Consistent' if same else '**Inconsistent**'))

    print('=== Split list ===')
    sa, sb = ma.get("split_manifest", {}), mb.get("split_manifest", {})
    for k in ("train_papers", "val_papers", "test_papers"):
        va, vb = sa.get(k), sb.get(k)
        # Compare only the set: the main graph's list comes from rng.permutation (shuffled), while side_json is traversed in sorted order,
        # Order does not affect anything; the three-side mask is what actually determines the graph, and it has been compared bit by bit above.
        same = set(va or []) == set(vb or [])
        ok = ok and same
        order_same = (va or []) == (vb or [])
        print('  %-14s set%s (%d papers) | order%s'
              % (k, 'Consistent' if same else '**Inconsistent**', len(va or []),
                 'same' if order_same else 'Different (does not affect, mask already matches bit by bit)'))

    print()
    print('Neutral check conclusion: %s' % ('**Passed** — the --side_json mechanism does not change the graph or the split ✅' if ok else '**Failed** ❌'))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
