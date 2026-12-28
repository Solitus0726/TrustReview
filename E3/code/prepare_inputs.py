#!/usr/bin/env python3
import hashlib
import json
import sys
from pathlib import Path

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT.parent))
import baseline_common as bc


def main():
    mpath = bc.E2_ROOT / "results" / "input_manifest.json"
    m = bc.read_json(mpath)
    out = {"reused_from": str(mpath.relative_to(bc.PAPER_ROOT)), "source_manifest_sha256": bc.sha256_file(mpath), "dataset_sha256": m["dataset_sha256"], "split_sha256": m["split_sha256"], "paper_text_recipe": m["paper_text_recipe"], "review_text_recipe": m["review_text_recipe"], "splits": {}}
    for split in ("validation", "test"):
        inputs = bc.load_inputs(split)
        h = hashlib.sha256()
        for r in inputs:
            h.update((str(r["row_id"]) + "\t" + r["Paper_id"] + "\t" + str(r["label"]) + "\t" + r["paper_text"] + "\t" + r["review_text"] + "\n").encode("utf-8"))
        if h.hexdigest() != m["splits"][split]["canonical_content_sha256"]:
            raise ValueError("E2/E3 canonical input hash mismatch")
        out["splits"][split] = {"n": len(inputs), "n_papers": len({r["Paper_id"] for r in inputs}), "canonical_content_sha256": h.hexdigest()}
    bc.write_json(E3_ROOT / "results" / "input_manifest.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("E3_INPUTS_OK")


if __name__ == "__main__":
    main()
