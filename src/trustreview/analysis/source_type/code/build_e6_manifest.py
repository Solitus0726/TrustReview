#!/usr/bin/env python3
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

E6 = Path(__file__).resolve().parents[1]
PAPER = E6.parent
REPO = PAPER.parents[1]
RESULTS = E6 / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
TZ = timezone(timedelta(hours=8))

RAW = REPO / "Full Experiments/code/data/rebu_reviews/dataset0416_rebuttal.csv"
SPLIT = PAPER / "E1/data/e1_split.csv"
WEIGHTS = PAPER / "E2/results/bootstrap_test_weights.npz"
DATA_ZIP = REPO / "data.zip"
XLSX_MEMBER = "data/dataset0416_rebuttal.xlsx"
TYPE_ORDER = ["Human-real", "LLM-real", "LLM-fake", "Spliced"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def type_name(source, label):
    if source == "original_review" and label == 0:
        return "Human-real"
    if source == "LLM" and label == 0:
        return "LLM-real"
    if source == "LLM" and label == 1:
        return "LLM-fake"
    if source == "concatenate" and label == 1:
        return "Spliced"
    raise ValueError("unexpected source x label: {} {}".format(source, label))


def count_dict(series):
    return {str(k): int(v) for k, v in sorted(series.items(), key=lambda kv: str(kv[0]))}


def read_xlsx_audit():
    import openpyxl
    from zipfile import ZipFile
    import io

    with ZipFile(DATA_ZIP) as z:
        info = z.getinfo(XLSX_MEMBER)
        h = hashlib.sha256()
        with z.open(XLSX_MEMBER) as f:
            while True:
                b = f.read(1024 * 1024)
                if not b:
                    break
                h.update(b)
        with z.open(XLSX_MEMBER) as f:
            wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
            sheets = list(wb.sheetnames)
            ws = wb[wb.sheetnames[0]]
            it = ws.iter_rows(values_only=True)
            header = [str(x) if x is not None else "" for x in next(it)]
            rows = list(it)
            wb.close()
    idx = {name: i for i, name in enumerate(header)}
    pre = [r[idx["pre_label"]] for r in rows] if "pre_label" in idx else []
    pre_nonempty = sum(v is not None and str(v).strip() != "" for v in pre)
    source_counts = Counter(str(r[idx["source"]]) for r in rows)
    label_counts = Counter(str(r[idx["label"]]) for r in rows)
    invalid_cols = [c for c in header if ("injected" in c.lower() or "human_fake" in c.lower() or "human-fake" in c.lower())]
    return {
        "zip_path": str(DATA_ZIP.relative_to(REPO)).replace("\\", "/"),
        "zip_bytes": DATA_ZIP.stat().st_size,
        "member": XLSX_MEMBER,
        "member_bytes": info.file_size,
        "member_sha256": h.hexdigest(),
        "sheet_names": sheets,
        "used_sheet": sheets[0],
        "rows_excluding_header": len(rows),
        "columns": header,
        "pre_label_nonempty": pre_nonempty,
        "source_counts": dict(source_counts),
        "label_counts": dict(label_counts),
        "injected_or_human_fake_columns": invalid_cols,
    }


def main():
    raw = pd.read_csv(RAW, low_memory=False)
    sp = pd.read_csv(SPLIT)
    assert len(raw) == 13747 and len(sp) == 13747
    assert list(raw.columns) == ["Paper_id", "title", "abstract", "reviewer", "review", "label", "source", "file_source"]
    assert sorted(sp["row_id"].astype(int).tolist()) == list(range(len(raw)))
    assert sp.set_index("row_id")["Paper_id"].equals(raw["Paper_id"])
    assert sp.set_index("row_id")["label"].astype(int).equals(raw["label"].astype(int))
    test = sp[sp["split"] == "test"].copy().sort_values("row_id").reset_index(drop=True)
    r = raw.iloc[test["row_id"].astype(int)].reset_index(drop=True)
    assert len(test) == 2067
    assert (test["Paper_id"].values == r["Paper_id"].values).all()
    assert (test["label"].astype(int).values == r["label"].astype(int).values).all()
    types = np.asarray([type_name(s, int(l)) for s, l in zip(r["source"], r["label"])], dtype=object)
    manifest = pd.DataFrame({"row_id": test["row_id"].astype(int), "Paper_id": test["Paper_id"],
                             "label": test["label"].astype(int), "source": r["source"], "type_name": types})
    assert len(manifest) == 2067
    assert manifest["row_id"].is_unique
    counts = manifest.groupby("type_name").agg(n_reviews=("row_id", "size"), n_papers=("Paper_id", "nunique"))
    expected = {"Human-real": (964, 435), "LLM-real": (111, 111), "LLM-fake": (441, 435), "Spliced": (551, 429)}
    for name, (n, p) in expected.items():
        assert int(counts.loc[name, "n_reviews"]) == n and int(counts.loc[name, "n_papers"]) == p
    manifest.to_csv(RESULTS / "E6_type_manifest.csv", index=False)

    w = np.load(WEIGHTS, allow_pickle=False)
    rowids_match = np.array_equal(w["row_ids"].astype(np.int64), manifest["row_id"].to_numpy(np.int64))
    assert rowids_match
    assert w["weights"].shape == (1000, 2067)
    assert int(w["seed"]) == 20261216 and int(w["reps"]) == 1000
    coverage = {}
    for name in TYPE_ORDER:
        mask = manifest["type_name"].to_numpy() == name
        sums = w["weights"][:, mask].sum(axis=1)
        coverage[name] = {"n": int(mask.sum()), "zero_weight_replicates": int((sums == 0).sum()),
                          "min_weight_sum": int(sums.min())}
        assert (sums > 0).all()

    xlsx = read_xlsx_audit()
    xlsx_counts = xlsx["source_counts"]
    csv_counts = {str(k): int(v) for k, v in raw["source"].value_counts().sort_index().items()}
    assert xlsx_counts == csv_counts
    assert xlsx["pre_label_nonempty"] == 0
    assert xlsx["rows_excluding_header"] == 13747
    assert xlsx["injected_or_human_fake_columns"] == []
    assert "pre_label" in xlsx["columns"]
    assert set(["source", "label", "file_source"]).issubset(xlsx["columns"])

    concat = raw[raw["source"] == "concatenate"]
    has_plus = concat["file_source"].astype(str).str.contains(r" \+ ", regex=True)
    two_parts = concat["file_source"].astype(str).str.split(" + ", regex=False).str.len() == 2
    json_ends = concat["file_source"].astype(str).str.endswith(".json")
    assert len(concat) == 3650 and bool(has_plus.all()) and bool(two_parts.all()) and bool(json_ends.all())

    by_split = {}
    for spl in ["train", "validation", "test"]:
        ids = sp.loc[sp["split"] == spl, "row_id"].astype(int).tolist()
        rr = raw.iloc[ids]["source"].astype(str) + "|" + raw.iloc[ids]["label"].astype(str)
        by_split[spl] = count_dict(rr.value_counts())
    all_counts = count_dict((raw["source"].astype(str) + "|" + raw["label"].astype(str)).value_counts())
    type_counts = count_dict(manifest["type_name"].value_counts())
    paper_counts = {t: int(manifest.loc[manifest["type_name"] == t, "Paper_id"].nunique()) for t in TYPE_ORDER}

    audit = {
        "status": "complete",
        "created_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "raw_csv": {"path": str(RAW.relative_to(REPO)).replace("\\", "/"), "sha256": sha256(RAW), "rows": len(raw), "columns": list(raw.columns)},
        "split": {"path": str(SPLIT.relative_to(REPO)).replace("\\", "/"), "sha256": sha256(SPLIT), "rows": len(sp), "counts": count_dict(sp["split"].value_counts())},
        "xlsx": xlsx,
        "counts": {"all_source_label": all_counts, "by_split": by_split, "test_type": type_counts, "test_type_papers": paper_counts},
        "type_definition": {"Human-real": "source=original_review and label=0", "LLM-real": "source=LLM and label=0",
                            "LLM-fake": "source=LLM and label=1", "Spliced": "source=concatenate and label=1"},
        "missing_categories": {"Injected": "no injected field/value or independent rows in CSV or XLSX; not evaluated",
                               "Human-fake": "not a separate type; source=concatenate,label=1 is Spliced"},
        "file_source": {"concatenate_rows": len(concat), "all_two_json_names_joined_by_plus": True,
                        "unique_file_source_values": int(concat["file_source"].nunique()),
                        "non_concatenate_nonempty": int(raw.loc[raw["source"] != "concatenate", "file_source"].notna().sum())},
        "bootstrap_weights": {"path": str(WEIGHTS.relative_to(REPO)).replace("\\", "/"), "sha256": sha256(WEIGHTS),
                              "shape": list(w["weights"].shape), "seed": int(w["seed"]), "reps": int(w["reps"]),
                              "row_ids_equal_manifest": bool(rowids_match), "coverage_by_type": coverage},
        "checks": ["raw/split row ids cover 0..13746", "Paper_id and label align to raw CSV",
                   "all four source x label types match planned counts", "test types sum to 2067",
                   "XLSX pre_label is nonempty in zero rows", "no injected or human-fake column in XLSX",
                   "all concatenate file_source values are two .json names joined by ' + '",
                   "bootstrap weights row ids match manifest and every type has positive weight in all 1000 reps"],
    }
    (RESULTS / "E6_type_scope_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E6_MANIFEST_BUILT", json.dumps({"rows": len(manifest), "type_counts": type_counts, "type_paper_counts": paper_counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
