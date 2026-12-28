#!/usr/bin/env python3
import json
import sys
from datetime import datetime
from pathlib import Path

E2 = Path(__file__).resolve().parents[1]
PAPER = E2.parent
sys.path.insert(0, str(PAPER))
import baseline_common as bc

RESULTS = E2 / "results"
SCORE = E2 / "scores" / "dovescore"


def main():
    passes = {}
    for split in ("validation", "test"):
        for p in ("primary", "repeat2"):
            path = SCORE / "{}_{}.jsonl".format(split, p)
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
            passes["{}_{}".format(split, p)] = {
                "path": str(path.relative_to(E2)).replace("\\", "/"), "sha256": bc.sha256_file(path),
                "bytes": path.stat().st_size, "n": len(rows), "n_valid": sum(bool(x.get("valid")) for x in rows),
                "n_sorter_fallback": sum(bool(x.get("sorter_fallback_used")) for x in rows),
                "sorter_fallback_rows": [x["row_id"] for x in rows if x.get("sorter_fallback_used")],
                "requests": sum(int(x["requests"]) for x in rows),
                "requests_failed_attempts_in_accepted_rows": sum(int(x["requests_failed"]) for x in rows),
                "prompt_tokens": sum(int(x["prompt_tokens"]) for x in rows),
                "completion_tokens": sum(int(x["completion_tokens"]) for x in rows),
                "prompt_cache_hit_tokens": sum(int(x["prompt_cache_hit_tokens"]) for x in rows),
                "prompt_cache_miss_tokens": sum(int(x["prompt_cache_miss_tokens"]) for x in rows),
                "first_generated_at": min(x["generated_at"] for x in rows),
                "last_generated_at": max(x["generated_at"] for x in rows),
                "returned_models": sorted(set(m for x in rows for m in x["returned_models"])),
                "reasoning_content_any": any(bool(x["reasoning_content_present"]) for x in rows),
            }
    result_files = {}
    for p in sorted(RESULTS.glob("dovescore_*")):
        if p.is_file() and p.name != "dovescore_provenance.json":
            result_files[p.name] = {"sha256": bc.sha256_file(p), "bytes": p.stat().st_size}
    code_files = ["dovescore_deepseek_adapter.py", "score_dovescore.py", "evaluate_dovescore.py", "analyze_dovescore_sensitivity.py", "check_dovescore_reproducibility.py", "verify_dovescore.py", "make_dovescore_provenance.py"]
    prov = {
        "status": "dovescore_complete",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "DoveScore (DeepSeek-V4.1-Flash-1214 API backend)",
        "upstream": {"repo": "https://github.com/dannalily/DoveScore", "commit": "9ccdc7510fd1e57e12a88d2cec58fd6f47bbdae2", "version": "0.1.0", "license": "Apache-2.0", "vendored_at": 'paper_revision/E2/third_party/DoveScore'},
        "api": {"provider": "DeepSeek official API", "base_url": "https://api.deepseek.com", "requested_model": "deepseek-flash", "documented_serving_version_as_of_2026_12_16": "DeepSeek-V4.1-Flash-1214", "thinking": "disabled per parse call via extra_body", "temperature": 0},
        "inputs": {"validation_sha256": bc.sha256_file(E2 / "inputs" / "e2_inputs_validation.csv"), "test_sha256": bc.sha256_file(E2 / "inputs" / "e2_inputs_test.csv")},
        "passes": passes,
        "threshold_lock_sha256": bc.sha256_file(RESULTS / "dovescore_thresholds_lock.json"),
        "result_files": result_files,
        "code_files": {x: bc.sha256_file(E2 / "code" / x) for x in code_files if (E2 / "code" / x).exists()},
        "raw_jsonl_git_policy": 'paper_revision/E2/scores/dovescore/*.jsonl is ignored by .gitignore and kept in the local archive; hashes are recorded above.',
        "final_audit_passed": json.loads((RESULTS / "dovescore_final_audit.json").read_text(encoding="utf-8"))["passed"],
        "training_seed_variance_applicable": False,
        "operational_repeat": {"n_eval_repeats": 2, "stability_check": json.loads((RESULTS / "dovescore_reproducibility.json").read_text(encoding="utf-8"))["stability_check"], "note": "Two calls at temperature 0 differed. Primary remains the main result; repeat2 is sensitivity, not training seed variance."},
        "approval": 'Project team approved domestic API for DoveScore. API key stored only in ignored the DEEPSEEK_API_KEY environment variable and never committed.',
    }
    (RESULTS / "dovescore_provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE dovescore_provenance.json")


if __name__ == "__main__":
    main()
