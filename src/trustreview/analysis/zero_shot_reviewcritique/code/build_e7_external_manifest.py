#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


E7_ROOT = Path(__file__).resolve().parents[1]
TZ = timezone(timedelta(hours=8))
EXPECTED_SHA256 = "adc097aa8405738969b61749b55078f5574490e9e2efb9f50955ed78cfe33353"
SOURCE_COMMIT = "629932bcfa31879b1df1e011e3cd7188aa3b9b46"
TYPE_LABEL_NAME = "E7_expert_deficient"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_text(s):
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


START = re.compile(r"A\s*B\s*S\s*T\s*R\s*A\s*C\s*T", re.I)
INTRO = re.compile(r"I\s*N\s*T\s*R\s*O\s*D\s*U\s*C\s*T\s*I\s*O\s*N", re.I)
NUMBERED_HEAD = re.compile(r"(?m)^\s*[0-9]{1,2}\.?\s+[A-Z][A-Za-z -]{3,}$")


def extract_abstract(body_text):
    head = body_text[:10000]
    m = START.search(head)
    if m is None:
        raise ValueError("abstract header not found in first 10000 chars")
    tail = body_text[m.end():]
    im = INTRO.search(tail)
    if im is not None:
        method = "introduction_pattern"
        end = im.start()
    else:
        hm = NUMBERED_HEAD.search(tail, 300)
        if hm is None:
            raise ValueError("no introduction or numbered-section boundary found")
        method = "numbered_heading_fallback"
        end = hm.start()
    raw = tail[:end]
    abstract = re.sub(r"\s+", " ", raw).strip()
    if len(abstract) < 400:
        raise ValueError("abstract too short: {}".format(len(abstract)))
    return abstract, {"start_char": int(m.end()), "end_char": int(m.end() + end),
                      "abstract_chars": len(abstract), "boundary_method": method}


def read_source(path):
    raw = Path(path).read_bytes()
    digest = sha256_bytes(raw)
    if digest != EXPECTED_SHA256:
        raise ValueError("ReviewCritique.jsonl sha256 mismatch: {}".format(digest))
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != 100:
        raise ValueError("expected 100 paper records, got {}".format(len(rows)))
    return rows, digest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(E7_ROOT / "inputs" / "ReviewCritique.jsonl"))
    ap.add_argument("--out-dir", default=str(E7_ROOT / "results"))
    ap.add_argument("--work-dir", default=str(E7_ROOT / "work"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    work = Path(args.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    rows, raw_sha = read_source(args.input)
    manifest = []
    texts = []
    abstracts = {}
    extraction = []
    review_counts = []
    for pi, rec in enumerate(rows):
        title = str(rec["title"]).strip()
        body = rec["body_text"]
        abstract, info = extract_abstract(body)
        abstracts["RC{:03d}".format(pi + 1)] = abstract
        extraction.append(dict(info, paper_uid="RC{:03d}".format(pi + 1), title=title))
        rkeys = [k for k in rec if k.startswith("review#")]
        rkeys = sorted(rkeys, key=lambda k: int(k.split("#")[1]))
        review_counts.append(len(rkeys))
        for rk in rkeys:
            review = rec[rk]
            if not isinstance(review, dict) or "review" not in review:
                raise ValueError("unexpected review object for {} {}".format(pi, rk))
            segs = review["review"]
            if not isinstance(segs, list) or not segs:
                raise ValueError("empty or bad segment list for {} {}".format(pi, rk))
            rels = [str(s.get("reliability", "")).strip() for s in segs]
            if any(x not in ("Yes", "No") for x in rels):
                raise ValueError("unexpected reliability values for {} {}: {}".format(pi, rk, Counter(rels)))
            no_count = sum(x == "No" for x in rels)
            review_text = " ".join(" ".join(str(s.get("segment_text", "")).split()) for s in segs).strip()
            if not review_text:
                raise ValueError("empty reconstructed review for {} {}".format(pi, rk))
            uid = "RC{:03d}_{}".format(pi + 1, rk.replace("#", ""))
            manifest.append({
                "review_uid": uid,
                "paper_uid": "RC{:03d}".format(pi + 1),
                "review_key": rk,
                "decision": str(rec["decision"]),
                "n_segments": len(segs),
                "n_no_segments": int(no_count),
                "n_yes_segments": int(len(segs) - no_count),
                "deficient_fraction": float(no_count / len(segs)),
                "expert_label": int(no_count > 0),
                "review_char_count": int(len(review_text)),
                "review_sha256": sha256_text(review_text),
                "title": title,
            })
            texts.append({"review_uid": uid, "paper_uid": "RC{:03d}".format(pi + 1),
                          "title": title, "abstract": abstract, "review_text": review_text})

    manifest = pd.DataFrame(manifest)
    expected_n = [100, 380, 272, 108]
    got = [len(rows), len(manifest), int(manifest.expert_label.sum()),
           int((manifest.expert_label == 0).sum())]
    if got != expected_n:
        raise ValueError("critical counts mismatch: {} expected {}".format(got, expected_n))
    if sorted(Counter(review_counts).items()) != [(3, 24), (4, 72), (5, 4)]:
        raise ValueError("review count distribution mismatch: {}".format(Counter(review_counts)))
    if manifest["review_uid"].nunique() != 380 or manifest["review_uid"].is_unique is False:
        raise ValueError("review uid not unique")
    if int(manifest["n_segments"].sum()) != 11376:
        raise ValueError("segment total mismatch")
    if int(manifest["n_no_segments"].sum()) != 712:
        raise ValueError("No total mismatch")
    for _, row in manifest.iterrows():
        if abs(row["deficient_fraction"] - row["n_no_segments"] / row["n_segments"]) > 1e-15:
            raise ValueError("deficient_fraction mismatch")
        if int(row["expert_label"]) != int(row["n_no_segments"] > 0):
            raise ValueError("label derivation mismatch")
        if row["review_uid"] not in {t["review_uid"] for t in texts}:
            raise ValueError("text record missing")

    manifest.to_csv(out / "E7_external_manifest.csv", index=False)
    with open(work / "E7_external_texts.jsonl", "w", encoding="utf-8") as fh:
        for t in texts:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    snapshot = {
        "created_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "source_name": "ReviewCritique.jsonl (human-written subset only)",
        "source_url": "https://github.com/jiangshdd/ReviewCritique/blob/main/data/ReviewCritique.jsonl",
        "source_commit": SOURCE_COMMIT,
        "source_sha256": raw_sha,
        "source_rows": len(rows),
        "review_rows": len(manifest),
        "papers": int(manifest["paper_uid"].nunique()),
        "review_count_per_paper": {str(k): int(v) for k, v in sorted(Counter(review_counts).items())},
        "review_level_counts": {"total": int(len(manifest)), "expert_deficient": int(manifest.expert_label.sum()),
                                "not_flagged": int((manifest.expert_label == 0).sum())},
        "segment_counts": {"total": int(manifest.n_segments.sum()), "No": int(manifest.n_no_segments.sum()),
                            "Yes": int(manifest.n_yes_segments.sum())},
        "label_rule": "expert_label=1 iff at least one expert-adjudicated reliability=No segment in the review",
        "label_name": TYPE_LABEL_NAME,
        "label_boundary": "derived review-level expert deficiency, not a fake-review gold label",
        "llm_generated_subset": "excluded, not read for the main manifest",
        "abstract_extraction": {"methods": dict(Counter(x["boundary_method"] for x in extraction)),
                                 "abstract_chars_min": int(min(x["abstract_chars"] for x in extraction)),
                                 "abstract_chars_median": float(np.median([x["abstract_chars"] for x in extraction])),
                                 "abstract_chars_max": int(max(x["abstract_chars"] for x in extraction)),
                                 "examples": extraction[:2]},
        "manifest_sha256": sha256_file(out / "E7_external_manifest.csv"),
    }
    (out / "E7_source_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E7_EXTERNAL_MANIFEST_BUILT", json.dumps({"rows": len(manifest), "papers": int(manifest.paper_uid.nunique()),
          "labels": snapshot["review_level_counts"], "segments": snapshot["segment_counts"],
          "abstract_methods": snapshot["abstract_extraction"]["methods"],
          "abstract_chars_median": snapshot["abstract_extraction"]["abstract_chars_median"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
