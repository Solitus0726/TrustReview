"""Content digest: when comparing graphs and score caches across machines, file hashes cannot be used.

Reason: the byte streams of dgl.save_graphs and np.savez_compressed depend on the serialization implementation and zlib version;
the same numeric values will be written as different bytes on two machines. Here it is changed to digest the "content":
  - Graph: node type/edge type lists, id sequences at both ends of each edge type, dtype+shape+raw bytes of each ndata/edata tensor
  - Score npz: dtype+shape+raw bytes of each array; meta takes only non-volatile fields (excluding created_at/git_commit)
If the output hex digests match, the artifacts on the two machines have identical content.

Usage:
  python content_digest.py graph --path data/small400/graph.bin
  python content_digest.py npz --path data/small400/scores_A_tau1.npz"""

import argparse
import hashlib
import json

import dgl
import numpy as np


def h_bytes(h, b):
    h.update(len(b).to_bytes(8, "little"))
    h.update(b)


def tensor_bytes(t):
    return t.detach().cpu().numpy().tobytes()


def graph_digest(path):
    glist, _ = dgl.load_graphs(str(path))
    g = glist[0]
    h = hashlib.sha256()
    h_bytes(h, "ntypes:{}".format(",".join(sorted(g.ntypes))).encode())
    for ntype in sorted(g.ntypes):
        h.update("N|{}".format(ntype).encode())
        ndata = g.nodes[ntype].data
        for key in sorted(ndata.keys()):
            t = ndata[key]
            h.update("|{}|{}|{}".format(key, str(t.dtype), tuple(t.shape)).encode())
            h_bytes(h, tensor_bytes(t))
    for etype in sorted(g.canonical_etypes, key=str):
        h.update("E|{}".format(etype).encode())
        src, dst = g.edges(etype=etype)
        h_bytes(h, src.numpy().astype(np.int64).tobytes())
        h_bytes(h, dst.numpy().astype(np.int64).tobytes())
        edata = g.edges[etype].data
        for key in sorted(edata.keys()):
            t = edata[key]
            h.update("|{}|{}|{}".format(key, str(t.dtype), tuple(t.shape)).encode())
            h_bytes(h, tensor_bytes(t))
    return {"path": str(path), "num_nodes": {nt: g.num_nodes(nt) for nt in g.ntypes},
            "num_edges": {str(e): g.num_edges(e) for e in g.canonical_etypes},
            "digest": h.hexdigest()}


def npz_digest(path, meta_keep=("tier", "tau", "lambda", "eps", "k", "fit_scope", "split", "seed",
                                "csv_sha256", "n_papers", "n_reviews", "n_claims", "single_review_papers",
                                "paper_text", "min_claim_words", "vocab_size", "n_segments")):
    z = np.load(str(path), allow_pickle=False)
    h = hashlib.sha256()
    for key in sorted(z.keys()):
        arr = z[key]
        if key == "meta_json":
            meta = json.loads(str(arr))
            sub = {k: meta.get(k) for k in meta_keep}
            h.update("M|{}".format(json.dumps(sub, sort_keys=True, ensure_ascii=False)).encode())
            continue
        h.update("A|{}|{}|{}".format(key, arr.dtype, arr.shape).encode())
        h_bytes(h, np.ascontiguousarray(arr).tobytes())
    return {"path": str(path), "keys": sorted(z.keys()), "digest": h.hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["graph", "npz"])
    ap.add_argument("--path", required=True)
    args = ap.parse_args()
    out = graph_digest(args.path) if args.kind == "graph" else npz_digest(args.path)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
