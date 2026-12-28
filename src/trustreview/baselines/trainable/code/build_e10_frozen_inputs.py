#!/usr/bin/env python3
# Materialize E8-B target validation/test inputs in the E2/E3 CSV schema.

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(rows):
    h = hashlib.sha256()
    for r in rows:
        h.update((str(r["row_id"]) + "\t" + r["Paper_id"] + "\t" +
                  str(r["label"]) + "\t" + r["paper_text"] + "\t" +
                  r["review_text"] + "\n").encode("utf-8"))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/workspace/trustreview/src/trustreview/training/reviewcritique/data/E8_assignment_manifest.csv")
    ap.add_argument("--texts", default="/workspace/trustreview/src/trustreview/analysis/zero_shot_reviewcritique/work/E7_external_texts.jsonl")
    ap.add_argument("--out", default="/workspace/trustreview/src/trustreview/baselines/trainable/frozen/input")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, "r", encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    with open(args.texts, "r", encoding="utf-8") as f:
        texts = {str(x["review_uid"]): x for x in
                 (json.loads(line) for line in f if line.strip())}
    assert len(texts) == 380
    b = [r for r in manifest if r["task"] == "fixed" and r["protocol"] == "B"]
    assert len(b) == 380
    uids = sorted(texts)
    assert set(uids) == {str(r["review_uid"]) for r in b}
    row_id = {u: i for i, u in enumerate(uids)}
    allrows = {}
    for split, splitname in (("train", "train"), ("val", "validation"), ("test", "test")):
        if split == "train":
            eligible = [r for r in b if r["natural_split"] == "train"]
        else:
            eligible = [r for r in b if r["natural_split"] == split and
                        r["use_for_" + split] == "True" and r["included"] == "True"]
        selected = sorted(eligible, key=lambda r: row_id[str(r["review_uid"])])
        rows = []
        for r in selected:
            uid = str(r["review_uid"])
            x = texts[uid]
            title = str(x["title"]).strip()
            abstract = str(x["abstract"]).strip()
            paper = (title + "\n\n" + abstract).strip()
            review = str(x["review_text"]).replace("\r\n", "\n").replace("\r", "\n").strip()
            assert paper and review
            rows.append({"row_id": str(row_id[uid]), "Paper_id": str(r["paper_uid"]),
                         "label": str(int(r["expert_label"])), "split": splitname,
                         "paper_text": paper, "review_text": review})
        assert len(rows) == {"train": 266, "validation": 56, "test": 58}[splitname]
        p = out / f"e8b_{splitname}.csv"
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["row_id", "Paper_id", "label", "split", "paper_text", "review_text"])
            w.writeheader()
            w.writerows(rows)
        allrows[splitname] = {
            "n": len(rows), "files": p.name, "csv_sha256": sha256_file(p),
            "canonical_content_sha256": canonical_hash(rows),
        }
        # Record the mapping in a separate file, not inside the input manifest.
        with open(out / f"e8b_{splitname}_row_ids.json", "w", encoding="utf-8") as f:
            json.dump([{"row_id": int(outrow["row_id"]), "review_uid": str(sel["review_uid"]),
                        "paper_uid": str(sel["paper_uid"]), "label": int(sel["expert_label"])}
                       for sel, outrow in zip(selected, rows)], f, indent=2)
    manifest_out = {
        "source": "E8 fixed B protocol; all 380 target reviews (train/validation/test); texts from E7_external_texts",
        "manifest": args.manifest, "texts": args.texts, "splits": allrows,
    }
    with open(out / "E10_frozen_input_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest_out, f, indent=2)
    for dest in (Path("/workspace/trustreview/src/trustreview/baselines/trainable/frozen/E2/results"),
                 Path("/workspace/trustreview/src/trustreview/baselines/trainable/frozen/E3/results")):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "input_manifest.json").write_text(
            json.dumps(manifest_out, indent=2), encoding="utf-8")
    print("E10_FROZEN_INPUTS_OK", {k: v["n"] for k, v in allrows.items()})


if __name__ == "__main__":
    main()
