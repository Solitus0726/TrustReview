# Full sentence-vector cache: used for the semantic version of the internal consistency feature (sem_*).
# claim = review sentence (min_words=5, same definition as edge_weight.sentences); segment = paper sentence (title+abstract, min_words=3).
# Model BAAI/bge-base-en-v1.5, normalize_embeddings=True (cosine = dot product), float32.
# Output npz: claims / segments / row_claim_ptr (each review's claim range in claims) + meta_json.
# Usage (server, working dir ~/trustreview/proj):
#   HF_ENDPOINT=https://hf-mirror.com python make_full_emb_cache.py \
#       --csv data/rebu_reviews/dataset0416_rebuttal.csv --out data/full_cache/emb_BAAI_bge_base_en_v1_5.npz

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import edge_weight as EW

DENSE_NAME = "BAAI/bge-base-en-v1.5"


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DENSE_NAME)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--paper_list", default=None)
    ap.add_argument("--min_claim_words", type=int, default=5)
    ap.add_argument("--min_seg_words", type=int, default=3)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    if args.paper_list:
        want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
        df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["paper_text"] = df["title"].fillna("").astype(str) + " " + df["abstract"].fillna("").astype(str)
    df["review_text"] = df["review"].fillna("").astype(str)
    papers = sorted(df.Paper_id.unique().tolist())

    seg_list, seg_owner = [], []
    for pid, txt in df.drop_duplicates("Paper_id")[["Paper_id", "paper_text"]].values:
        for s in EW.sentences(txt, min_words=args.min_seg_words):
            seg_list.append(s)
            seg_owner.append(pid)

    claims, claim_row, ptr = [], [], []
    for i, txt in enumerate(df["review_text"].values):
        cs = EW.sentences(txt, min_words=args.min_claim_words)
        ptr.append((len(claims), len(claims) + len(cs)))
        for c in cs:
            claims.append(c)
            claim_row.append(i)

    print('%d papers / %d reviews / %d segments / %d claims' % (len(papers), len(df), len(seg_list), len(claims)))
    print('Per-paper segment median %.1f; per-reviewer-claim median %.1f' % (
        np.median([sum(1 for o in seg_owner if o == p) for p in papers]),
        np.median([b - a for a, b in ptr])))

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model, device=args.device)
    print('Model %s | device %s | batch %d' % (args.model, args.device, args.batch_size))
    C = model.encode(claims, batch_size=args.batch_size, normalize_embeddings=True,
                     show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    S = model.encode(seg_list, batch_size=args.batch_size, normalize_embeddings=True,
                     show_progress_bar=True, convert_to_numpy=True).astype(np.float32)

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.basename(os.path.abspath(__file__)),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "model": args.model, "device": args.device, "batch_size": args.batch_size,
        "normalize_embeddings": True,
        "csv": os.path.abspath(args.csv), "csv_sha256": sha256_file(args.csv),
        "min_claim_words": args.min_claim_words, "min_seg_words": args.min_seg_words,
        "n_papers": len(papers), "n_reviews": int(len(df)),
        "n_claims": len(claims), "n_segments": len(seg_list),
        "dim": int(C.shape[1]),
        "note": 'claim=review split into sentences min_words=5 (same setting as edge_weight.sentences); segment=title+abstract split into sentences min_words=3; float32 already normalized',
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out,
                        claims=C, segments=S,
                        seg_owner=np.array(seg_owner),
                        row_id=df["_row_id"].to_numpy().astype(np.int64),
                        claim_row=np.array(claim_row, dtype=np.int64),
                        row_claim_ptr=np.array(ptr, dtype=np.int64),
                        meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
    print('Write out %s (%.1f MB)' % (os.path.abspath(args.out), os.path.getsize(args.out) / 1e6))
    print('self-check: claim norm median %.6f, segment norm median %.6f (should be ≈1)'
          % (float(np.median(np.linalg.norm(C, axis=1))), float(np.median(np.linalg.norm(S, axis=1)))))


if __name__ == "__main__":
    main()
