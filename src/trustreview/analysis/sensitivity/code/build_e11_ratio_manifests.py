#!/usr/bin/env python3
# Build E11 target-domain ratio splits without changing E8 manifests.

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


REPO_ROOT = Path(__file__).resolve().parents[4]
E8_ROOT = REPO_ROOT / 'Paper revision' / 'Stage 2' / "E8"
DEFAULT_E7_MANIFEST = REPO_ROOT / 'Paper revision' / 'Stage 1' / "E7" / "results" / "E7_external_manifest.csv"
SPLIT_SEED = 1088
EXPECTED_N = 380
EXPECTED_PAPERS = 100
RATIOS = {
    "60_20_20": {"train": 60, "val": 20, "test": 20, "holdout": 0.40},
    "80_10_10": {"train": 80, "val": 10, "test": 10, "holdout": 0.20},
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strata(rate):
    return 0 if rate <= 0.25 else (1 if rate <= 0.75 else 2)


def sampling_seed(task, fold, split):
    # E11 has its own namespace; E8 sampling seeds remain untouched.
    key = f"TrustReview-E11-sampling-v1|{task}|{fold}|{split}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def sample_split(rows, task, split):
    rows = rows.sort_values("review_uid")
    neg = rows[rows["expert_label"] == 0]
    pos = rows[rows["expert_label"] == 1]
    seed = sampling_seed(task, -1, split)
    rng = np.random.default_rng(seed)
    keep = int(min(len(pos), np.floor(1.5 * len(neg))))
    chosen = np.sort(rng.choice(pos.index.to_numpy(), size=keep, replace=False))
    selected = pd.concat([neg, rows.loc[chosen]], axis=0).sort_values("review_uid")
    return set(selected["review_uid"].tolist()), seed


def split_papers(df, ratio_key):
    spec = RATIOS[ratio_key]
    papers = (df.groupby("paper_uid")
              .agg(n=("review_uid", "size"), pos=("expert_label", "sum"))
              .reset_index().sort_values("paper_uid"))
    papers["neg"] = papers["n"] - papers["pos"]
    papers["stratum"] = [strata(p) for p in papers["pos"] / papers["n"]]
    train_p, tmp_p = train_test_split(
        papers, test_size=spec["holdout"], random_state=SPLIT_SEED,
        stratify=papers["stratum"])
    val_p, test_p = train_test_split(
        tmp_p, test_size=0.50, random_state=SPLIT_SEED, stratify=tmp_p["stratum"])
    assert (len(train_p), len(val_p), len(test_p)) == (
        spec["train"], spec["val"], spec["test"])
    roles = {}
    for split, frame in (("train", train_p), ("val", val_p), ("test", test_p)):
        for pid in frame["paper_uid"]:
            roles[pid] = split
    assert set(roles) == set(papers["paper_uid"])
    out = df.copy()
    out["natural_split"] = out["paper_uid"].map(roles)
    assert out["natural_split"].notna().all()
    for split in ("train", "val", "test"):
        sub = out[out["natural_split"] == split]
        assert len(sub) > 0 and sub["expert_label"].nunique() == 2
    return out, papers, roles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_E7_MANIFEST))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "ratio_splits"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest)
    need = {"review_uid", "paper_uid", "expert_label"}
    assert need.issubset(df.columns)
    assert len(df) == EXPECTED_N and df["review_uid"].is_unique
    assert df["paper_uid"].nunique() == EXPECTED_PAPERS
    df["expert_label"] = df["expert_label"].astype(int)
    assert df["expert_label"].value_counts().to_dict() == {1: 272, 0: 108}
    for ratio_key in RATIOS:
        task = f"ratio_{ratio_key}"
        d, papers, roles = split_papers(df, ratio_key)
        selected_a = {}
        seeds = {}
        for split in ("train", "val", "test"):
            chosen, seed = sample_split(d[d["natural_split"] == split], task, split)
            selected_a[split] = chosen
            seeds[split] = seed
        assign_rows = []
        for protocol in ("A", "B"):
            for _, row in d.iterrows():
                split = row["natural_split"]
                uid = row["review_uid"]
                include = uid in selected_a[split]
                if protocol == "B" and split in ("val", "test"):
                    include = True
                assign_rows.append({
                    "task": "fixed", "fold": -1, "protocol": protocol,
                    "review_uid": uid, "paper_uid": row["paper_uid"],
                    "expert_label": int(row["expert_label"]),
                    "natural_split": split, "included": bool(include),
                    "use_for_train": bool(include and split == "train"),
                    "use_for_val": bool(include and split == "val"),
                    "use_for_test": bool(include and split == "test"),
                    "sampling_seed": int(seeds[split]),
                })
        out_df = pd.DataFrame(assign_rows)
        assert len(out_df) == 2 * 380
        for protocol in ("A", "B"):
            for split in ("train", "val", "test"):
                sub = out_df[out_df.protocol.eq(protocol) & out_df.natural_split.eq(split)]
                chosen = sub[sub.included]
                assert len(chosen) > 0
                assert chosen["expert_label"].nunique() == 2
        b = out_df[out_df.protocol.eq("B")].copy()
        summary = {}
        for split in ("train", "val", "test"):
            sub = b[b.natural_split.eq(split) & b.included]
            summary[split] = {"papers": int(sub.paper_uid.nunique()), "reviews": int(len(sub)),
                              "positive": int(sub.expert_label.sum()),
                              "negative": int((sub.expert_label == 0).sum())}
        # Keep A rows only for the E8 build script schema; the B view is E11's context.
        stamp = {"ratio": ratio_key, "task": task, "split_seed": SPLIT_SEED,
                 "sampling_seeds": {k: int(v) for k, v in seeds.items()}, "target_ratio_only": True,
                 "protocol": "B", "counts": summary, "source_sha256": sha256_file(args.manifest)}
        manifest_path = out / f"E11_ratio_{ratio_key}_assignment_manifest.csv"
        out_df.to_csv(manifest_path, index=False)
        audit_path = out / f"E11_ratio_{ratio_key}_audit.json"
        audit_path.write_text(json.dumps(stamp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("RATIO_MANIFEST", ratio_key, summary, manifest_path, flush=True)


if __name__ == "__main__":
    main()
