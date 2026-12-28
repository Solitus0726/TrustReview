#!/usr/bin/env python3
import importlib.metadata as md
import os
import sys
from pathlib import Path

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT.parent))
import baseline_common as bc


def main():
    import numpy as np
    import torch
    import transformers
    files = bc.read_json(E3_ROOT / "results" / "model_files_manifest.json")
    inman = bc.read_json(E3_ROOT / "results" / "input_manifest.json")
    common = {"code_commit": os.environ.get("E3_GIT_COMMIT") or os.environ.get("E1_GIT_COMMIT"), "git_head_at_record": os.popen("git rev-parse HEAD 2>/dev/null").read().strip(), "python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__, "scikit_learn": md.version("scikit-learn"), "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "device": "cuda", "input_manifest_sha256": bc.sha256_file(E3_ROOT / "results" / "input_manifest.json"), "dataset_sha256": inman["dataset_sha256"], "split_sha256": inman["split_sha256"]}
    for key, cfgname, audit_prefix in (("cosine", "cosine.json", "cosine"), ("nli", "nli.json", "nli")):
        cfg = bc.read_json(E3_ROOT / "configs" / cfgname)
        rec = {"method": key, "model_id": cfg["model_id"], "revision": cfg["revision"], "license": cfg["license"], "model_dir_relpath": cfg["model_dir_relpath"], "weight_sha256": cfg["weight_sha256"], "model_files": files[{"cosine": "all-MiniLM-L6-v2", "nli": "nli-deberta-v3-base"}[key]], "config": cfg, "common_environment": common, "commands": [f"/opt/conda/envs/e2/bin/python E3/code/score_{key}.py --split validation", f"/opt/conda/envs/e2/bin/python E3/code/score_{key}.py --split test", f"/opt/conda/envs/e2/bin/python E3/code/score_{key}.py --split validation --repeat-id 2", f"/opt/conda/envs/e2/bin/python E3/code/score_{key}.py --split test --repeat-id 2"], "scoring_artifacts": {}}
        for p in sorted((E3_ROOT / "results").glob(audit_prefix + "_audit_*.json")):
            rec["scoring_artifacts"][p.name] = {"sha256": bc.sha256_file(p), "content": bc.read_json(p)}
        for p in sorted((E3_ROOT / "scores").glob(audit_prefix + "_*.csv")):
            rec["scoring_artifacts"][p.name] = {"sha256": bc.sha256_file(p), "bytes": p.stat().st_size}
        for p in sorted((E3_ROOT / "results").glob(audit_prefix + "_sentence_details_*.csv")):
            rec["scoring_artifacts"][p.name] = {"sha256": bc.sha256_file(p), "bytes": p.stat().st_size}
        for p in [E3_ROOT / "results" / f"nli_input_audit_{s}{suffix}.csv" for s in ("validation", "test") for suffix in ("", "_repeat2")] if key == "nli" else []:
            if p.exists():
                rec["scoring_artifacts"][p.name] = {"sha256": bc.sha256_file(p), "bytes": p.stat().st_size}
        if key == "cosine":
            p = E3_ROOT / "results" / "input_length_audit.csv"
            if p.exists():
                rec["input_length_audit_sha256"] = bc.sha256_file(p)
        bc.write_json(E3_ROOT / "results" / f"provenance_{key}.json", rec)
    print("E3_PROVENANCE_OK")


if __name__ == "__main__":
    main()
