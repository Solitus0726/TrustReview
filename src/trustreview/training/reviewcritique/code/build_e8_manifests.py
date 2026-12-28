#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


E8_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_MANIFEST = REPO_ROOT / 'Paper revision' / 'Stage 1' / "E7" / "results" / "E7_external_manifest.csv"
FIXED_SEED = 1088
CV_SEED = 20261216
EXPECTED_N = 380
EXPECTED_PAPERS = 100


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strata(pos):
    rate = pos / pos.denominator if hasattr(pos, "denominator") else pos
    return 0 if rate <= 0.25 else (1 if rate <= 0.75 else 2)


def summary(rows):
    return {
        "papers": int(rows["paper_uid"].nunique()),
        "reviews": int(len(rows)),
        "positive": int(rows["expert_label"].sum()),
        "negative": int((rows["expert_label"] == 0).sum()),
    }


def sampling_seed(task, fold, split):
    key = "TrustReview-E8-sampling-v1|{}|{}|{}".format(task, fold, split).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def sample_positive(rows, task, fold, split):
    rows = rows.sort_values("review_uid").copy()
    neg = rows[rows["expert_label"] == 0].copy()
    pos = rows[rows["expert_label"] == 1].copy()
    n_keep = min(len(pos), int(np.floor(1.5 * len(neg))))
    seed = sampling_seed(task, fold, split)
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(pos.index.to_numpy(), size=n_keep, replace=False))
    selected = neg.copy()
    selected = pd.concat([selected, rows.loc[chosen]], axis=0).sort_values("review_uid")
    assert len(selected) == len(rows.loc[selected.index, :])
    assert len(selected) == len(neg) + n_keep
    assert (selected["expert_label"] == 0).sum() == len(neg)
    assert (selected["expert_label"] == 1).sum() == n_keep
    return selected["review_uid"].tolist(), seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--out", default=str(E8_ROOT / "data"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = Path(args.manifest)

    df = pd.read_csv(path)
    need = {"review_uid", "paper_uid", "expert_label"}
    assert need.issubset(df.columns), sorted(need - set(df.columns))
    assert len(df) == EXPECTED_N and df["review_uid"].is_unique
    assert df["paper_uid"].nunique() == EXPECTED_PAPERS
    df["expert_label"] = df["expert_label"].astype(int)
    assert df["expert_label"].value_counts().to_dict() == {1: 272, 0: 108}
    assert not df["review_uid"].duplicated().any()

    papers = (df.groupby("paper_uid")
              .agg(n=("review_uid", "size"), pos=("expert_label", "sum"))
              .reset_index()
              .sort_values("paper_uid"))
    papers["neg"] = papers["n"] - papers["pos"]
    papers["stratum"] = [strata(p) for p in papers["pos"] / papers["n"]]
    assert papers["stratum"].value_counts().sort_index().to_dict() == {0: 11, 1: 53, 2: 36}

    # Fixed 70/15/15 split. The seed was selected before seeing any E8 model result to
    # reproduce the already documented validation/test review and label counts.
    train_p, tmp_p = train_test_split(
        papers, test_size=0.30, random_state=FIXED_SEED, stratify=papers["stratum"]
    )
    val_p, test_p = train_test_split(
        tmp_p, test_size=0.50, random_state=FIXED_SEED, stratify=tmp_p["stratum"]
    )
    fixed_roles = {}
    for split, frame in [("train", train_p), ("val", val_p), ("test", test_p)]:
        for pid in frame["paper_uid"]:
            fixed_roles[pid] = split
    assert set(fixed_roles) == set(papers["paper_uid"])

    # Five-fold paper-group split. Each test fold has 20 papers. From the remaining
    # 80 papers, 16 are assigned to validation and 64 to training.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    paper_role_rows = []
    for f, (rest_pos, test_pos) in enumerate(skf.split(papers, papers["stratum"])):
        rest = papers.iloc[rest_pos]
        test = papers.iloc[test_pos]
        ti, vi = train_test_split(
            np.arange(len(rest)), test_size=0.20, random_state=CV_SEED + f,
            stratify=rest["stratum"].to_numpy()
        )
        tr, va = rest.iloc[ti], rest.iloc[vi]
        assert (len(tr), len(va), len(test)) == (64, 16, 20)
        for split, frame in [("train", tr), ("val", va), ("test", test)]:
            for _, p in frame.iterrows():
                paper_role_rows.append({
                    "task": "cv", "fold": f, "paper_uid": p["paper_uid"], "split": split,
                    "n": int(p["n"]), "pos": int(p["pos"]), "neg": int(p["neg"]),
                    "stratum": int(p["stratum"]),
                })
    cv_papers = pd.DataFrame(paper_role_rows).sort_values(["fold", "paper_uid"]).reset_index(drop=True)
    for f in range(5):
        sub = cv_papers[cv_papers["fold"] == f]
        assert set(sub["paper_uid"]) == set(papers["paper_uid"])
        for split in ("train", "val", "test"):
            ss = sub[sub["split"] == split]
            assert ss["pos"].sum() > 0 and ss["neg"].sum() > 0

    # Fixed paper table.
    fixed_papers = papers.copy()
    fixed_papers["split"] = fixed_papers["paper_uid"].map(fixed_roles)
    assert fixed_papers["split"].value_counts().to_dict() == {"train": 70, "val": 15, "test": 15}
    fixed_counts = {}
    for split in ("train", "val", "test"):
        s = df.merge(fixed_papers.loc[fixed_papers["split"] == split, ["paper_uid"]], on="paper_uid", how="inner")
        fixed_counts[split] = summary(s)
    assert fixed_counts == {
        "train": {"papers": 70, "reviews": 266, "positive": 192, "negative": 74},
        "val": {"papers": 15, "reviews": 56, "positive": 39, "negative": 17},
        "test": {"papers": 15, "reviews": 58, "positive": 41, "negative": 17},
    }, fixed_counts

    # Row assignments for every task/fold/protocol. The split is the natural paper split.
    # "included" means the row is present in that protocol's subset after A sampling.
    assign_rows = []
    natural_rows = []
    for task, fold_list in [("fixed", [None]), ("cv", list(range(5)))]:
        for fold in fold_list:
            if task == "fixed":
                paper_roles = fixed_papers.set_index("paper_uid")[["split"]].copy()
            else:
                paper_roles = (cv_papers[cv_papers["fold"] == fold]
                               .set_index("paper_uid")[["split"]].copy())
            d = df.copy()
            d["natural_split"] = d["paper_uid"].map(paper_roles["split"])
            assert d["natural_split"].notna().all()
            natural_rows.append(pd.DataFrame({
                "task": task, "fold": -1 if fold is None else int(fold),
                **{c: d[c] for c in ["review_uid", "paper_uid", "expert_label", "natural_split"]},
            }))
            selected_by_split = {}
            seeds = {}
            for split in ("train", "val", "test"):
                sel, sd = sample_positive(d[d["natural_split"] == split], task, -1 if fold is None else fold, split)
                selected_by_split[split] = set(sel)
                seeds[split] = sd
            for protocol in ("A", "B"):
                for _, row in d.iterrows():
                    uid = row["review_uid"]
                    split = row["natural_split"]
                    keep = uid in selected_by_split[split]
                    if protocol == "B" and split in ("val", "test"):
                        keep = True
                    assign_rows.append({
                        "task": task, "fold": -1 if fold is None else int(fold),
                        "protocol": protocol, "review_uid": uid, "paper_uid": row["paper_uid"],
                        "expert_label": int(row["expert_label"]), "natural_split": split,
                        "included": bool(keep),
                        "use_for_train": bool(keep and split == "train"),
                        "use_for_val": bool(keep and split == "val"),
                        "use_for_test": bool(keep and split == "test"),
                        "sampling_seed": seeds[split],
                    })

    assignment = pd.DataFrame(assign_rows)
    natural = pd.concat(natural_rows, ignore_index=True)
    audit = {
        "source_manifest": str(path), "source_manifest_sha256": sha256_file(path),
        "rules": {
            "fixed_seed": FIXED_SEED, "cv_seed": CV_SEED,
            "fixed_procedure": "paper positive-rate stratum <=0.25, <=0.75, >0.75; train_test_split 0.30 then validation/test 0.5",
            "cv_procedure": "StratifiedKFold(5, shuffle) on stratum; within remaining 80, train_test_split 20 percent validation",
            "sampling": "keep all negatives; sample min(all positives, floor(1.5 * negatives)) positives without replacement",
            "sampling_seeds": "first four bytes of sha256('TrustReview-E8-sampling-v1|task|fold|split'), big endian",
        },
        "fixed": {"natural": {k: fixed_counts[k] for k in ("train", "val", "test")},
                  "protocols": {}, "seed": FIXED_SEED},
        "cv": {"folds": [], "seed": CV_SEED},
    }
    for protocol in ("A", "B"):
        audit["fixed"]["protocols"][protocol] = {}
        for split in ("train", "val", "test"):
            sub = assignment[(assignment["task"] == "fixed") & (assignment["protocol"] == protocol) &
                             (assignment["included"]) & (assignment["natural_split"] == split)]
            audit["fixed"]["protocols"][protocol][split] = summary(sub)
    for f in range(5):
        au = {"fold": f, "natural": {}, "protocols": {}}
        for split in ("train", "val", "test"):
            sub = natural[(natural["task"] == "cv") & (natural["fold"] == f) & (natural["natural_split"] == split)]
            au["natural"][split] = summary(sub)
        for protocol in ("A", "B"):
            au["protocols"][protocol] = {}
            for split in ("train", "val", "test"):
                sub = assignment[(assignment["task"] == "cv") & (assignment["fold"] == f) &
                                 (assignment["protocol"] == protocol) & (assignment["included"]) &
                                 (assignment["natural_split"] == split)]
                au["protocols"][protocol][split] = summary(sub)
        audit["cv"]["folds"].append(au)

    # Required properties.
    check = assignment[assignment["included"]]
    for _, r in check.iterrows():
        assert int(r["expert_label"]) in (0, 1)
    for task in ("fixed", "cv"):
        tabs = check[check["task"] == task]
        for keys, grp in tabs.groupby(["task", "fold", "protocol", "natural_split"], dropna=False):
            # natural_split already equals the role and included filter preserves role
            assert len(grp) > 0
            pos, neg = int(grp["expert_label"].sum()), int((grp["expert_label"] == 0).sum())
            assert pos > 0 and neg > 0, (keys, pos, neg)
            if keys[2] == "A" or keys[3] == "train":
                assert max(pos, neg) <= 1.5 * min(pos, neg) + 1e-9, (keys, pos, neg)
    assert assignment["review_uid"].nunique() == 380
    assert assignment.groupby(["task", "fold", "protocol"]).size().eq(380).all()

    # Write frozen CSV artifacts.
    fixed_papers.to_csv(out / "E8_fixed_papers.csv", index=False)
    cv_papers.to_csv(out / "E8_cv_papers.csv", index=False)
    assignment.to_csv(out / "E8_assignment_manifest.csv", index=False)
    natural.to_csv(out / "E8_natural_split_manifest.csv", index=False)
    with (out / "E8_manifest_audit.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
