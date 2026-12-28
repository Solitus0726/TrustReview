# 造"全文版"词法臂的 npz：与 W1_lexical 同一套口径，只把论文侧文本从 title+abstract 换成带正文。
#   paper_text = title + abstract [+ 正文前 budget 个词；budget=0 表示整篇正文]
# 正文 = 按章节顺序拼接，剔除标题命中 abstract/references/bibliography/acknowledg/appendix/supplement 的章节。
# 拿不到正文的论文退回 title+abstract（比例会写进 meta 与 stdout）。
# 输出 schema 与 data/arm_weights/*.npz 一致（row_id/s/z/w/meta_json），可直接喂 --edge_feature 或 --edge_weight。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python make_fulltext_arm.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --paper_list /workspace/trustreview/results/small400-sample.txt \
#       --sections data/sections/sections.jsonl --out data/arm_weights/W1full.npz --budget 0

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

import edge_weight as EW
import paper_text_probe as PTP


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=os.path.dirname(os.path.abspath(__file__)),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--paper_list", required=True)
    ap.add_argument("--sections", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="W1full")
    ap.add_argument("--budget", type=int, default=0, help="正文取前多少词，0 表示整篇")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_claim_words", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    want = [ln.strip() for ln in open(args.paper_list, encoding="utf-8") if ln.strip()]
    df = df[df.Paper_id.isin(want)].reset_index(drop=True)
    df["review_text"] = df["review"].fillna("").astype(str)
    papers = sorted(df.Paper_id.unique().tolist())
    tr_p, _, _ = EW.split_papers(papers, args.seed)
    train_papers = set(tr_p)
    train_rows = set(df.index[df.Paper_id.isin(train_papers)].tolist())

    secs = PTP.load_papers(args.sections)
    uniq = df.drop_duplicates("Paper_id")
    base = {r.Paper_id: str(r.title) + " " + str(r.abstract) for r in uniq.itertuples()}

    texts, n_body = {}, 0
    body_words = []
    for pid in papers:
        if pid in secs and len(secs[pid]["body"].split()) > 0:
            n_body += 1
            body = PTP.pick_words(secs[pid]["body"], "head", args.budget if args.budget > 0 else None)
            texts[pid] = base[pid] + " " + body
            body_words.append(len(secs[pid]["body"].split()))
        else:
            texts[pid] = base[pid]

    seg_list, seg_owner = [], []
    for pid in papers:
        for s in EW.sentences(texts[pid], min_words=3):
            seg_list.append(s)
            seg_owner.append(pid)
    claims, claim_row = [], []
    for i, txt in enumerate(df["review_text"].values):
        for c in EW.sentences(txt, min_words=args.min_claim_words):
            claims.append(c)
            claim_row.append(i)
    claim_row = np.array(claim_row)

    fit_seg = [s for s, pid in zip(seg_list, seg_owner) if pid in train_papers]
    fit_claim = [c for c, r in zip(claims, claim_row) if r in train_rows]
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
    vec.fit(fit_seg + fit_claim)
    X_seg = vec.transform(seg_list)
    X_claim = vec.transform(claims)

    seg_by_paper = defaultdict(list)
    for j, pid in enumerate(seg_owner):
        seg_by_paper[pid].append(j)
    claim_by_row = defaultdict(list)
    for j, r in enumerate(claim_row):
        claim_by_row[r].append(j)

    s = np.zeros(len(df), dtype=np.float64)
    for i in range(len(df)):
        cidx = claim_by_row.get(i, [])
        if not cidx:
            continue
        sidx = seg_by_paper[df.Paper_id.iat[i]]
        sim = (X_claim[cidx] @ X_seg[sidx].T).toarray()
        s[i] = sim.max(axis=1).mean()

    # 论文内相对化与 softmax（与 edge_weight.py 完全一致）
    z = np.zeros(len(df), dtype=np.float64)
    w = np.ones(len(df), dtype=np.float64)
    single = 0
    for pid, gidx in df.groupby("Paper_id").indices.items():
        vals = s[gidx]
        if len(gidx) < 2:
            single += 1
            z[gidx] = 0.0
            w[gidx] = 1.0 / len(gidx)
            continue
        mu, sd = vals.mean(), vals.std(ddof=0)
        z[gidx] = (vals - mu) / (sd + 1e-6)
        e = np.exp(z[gidx] / args.tau)
        w[gidx] = e / e.sum()

    has_body = np.array([1 if (p in secs and len(secs[p]["body"].split()) > 0) else 0 for p in papers])
    lab = df["label"].to_numpy().astype(int)
    rows_with_body = df.Paper_id.isin([p for p in papers if p in secs and len(secs[p]["body"].split()) > 0]).to_numpy()

    meta = {
        "arm": args.arm, "tier": args.arm,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "script": os.path.basename(os.path.abspath(__file__)),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "reused": {"edge_weight.py": sha256_file(EW.__file__),
                   "paper_text_probe.py": sha256_file(PTP.__file__)},
        "csv": os.path.abspath(args.csv), "csv_sha256": sha256_file(args.csv),
        "paper_list_sha256": sha256_file(args.paper_list),
        "sections": os.path.abspath(args.sections), "sections_sha256": sha256_file(args.sections),
        "paper_text": "title+abstract+body" if args.budget <= 0 else "title+abstract+body_head%d" % args.budget,
        "body_rule": "按章节顺序拼接，剔除 abstract/references/bibliography/acknowledg/appendix/supplement",
        "budget": args.budget, "tau": args.tau, "seed": args.seed,
        "min_claim_words": args.min_claim_words,
        "fit_scope": "train", "split": "paper",
        "n_papers": len(papers), "n_papers_with_body": int(has_body.sum()),
        "n_rows": int(len(df)), "n_rows_with_body": int(rows_with_body.sum()),
        "n_segments": len(seg_list), "n_claims": len(claims), "vocab_size": int(len(vec.vocabulary_)),
        "body_words_median": float(np.median(body_words)) if body_words else 0.0,
        "single_review_papers": single,
        "s_mean": float(s.mean()), "z_mean": float(z.mean()), "w_mean": float(w.mean()),
        "direction": "一致性分（越高越可信）",
        "auc_s_true_first_full": float(roc_auc_score(1 - lab, s)),
        "auc_z_true_first_full": float(roc_auc_score(1 - lab, z)),
        "auc_z_true_first_rows_with_body": float(roc_auc_score(1 - lab[rows_with_body], z[rows_with_body])),
        "note": "论文侧换成全文的词法档；与 W1_lexical 只差 paper_text",
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, row_id=df["_row_id"].to_numpy().astype(np.int64),
                        s=s.astype(np.float32), z=z.astype(np.float32), w=w.astype(np.float32),
                        meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
    print("写出 %s（%.1f KB）" % (os.path.abspath(args.out), os.path.getsize(args.out) / 1e3))
    print("论文 %d 篇（有正文 %d 篇）/ 行 %d（有正文行 %d）/ 段落 %d / 词表 %d"
          % (len(papers), int(has_body.sum()), len(df), int(rows_with_body.sum()),
             len(seg_list), len(vec.vocabulary_)))
    print("离线 AUC（正类=真）：s 全子集 %.4f | z 全子集 %.4f | z 有正文行 %.4f"
          % (meta["auc_s_true_first_full"], meta["auc_z_true_first_full"],
             meta["auc_z_true_first_rows_with_body"]))


if __name__ == "__main__":
    main()
