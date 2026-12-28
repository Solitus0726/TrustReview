#!/usr/bin/env python3
# Wait for the completed E2 artifacts and then execute the pre-registered E3 scoring sequence.
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

E3_ROOT = Path(__file__).resolve().parents[1]
PAPER_ROOT = E3_ROOT.parent
LOGS = E3_ROOT / "logs"
PY = "/opt/conda/envs/e2/bin/python"
CODE = E3_ROOT / "code"


def run_step(name, script, extra=None):
    cmd = [PY, str(CODE / script)] + (extra or [])
    lp = LOGS / f"{name}.log"
    with open(lp, "a", encoding="utf-8") as f:
        f.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} CMD {cmd}\n"); f.flush()
        env = os.environ.copy()
        env["HF_HOME"] = "/workspace/trustreview/hf_cache"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["E3_GIT_COMMIT"] = os.environ.get("E3_GIT_COMMIT") or "b681eb95733119daf2aca9e25eb9aa40eb42d7bd"
        rc = subprocess.run(cmd, cwd=str(CODE), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"E3 step failed rc={rc}: {name}")
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "STEP_OK", name, flush=True)


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    exitp = E3_ROOT / "results" / "E3_pipeline.exit"
    if exitp.exists():
        exitp.unlink()
    lf = open(LOGS / "night_pipeline.log", "a", encoding="utf-8")
    lf.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} E3_PIPELINE_WAITING_E2\n"); lf.flush()
    e2exit = PAPER_ROOT / "E2" / "results" / "E2_pipeline.exit"
    while not e2exit.exists():
        time.sleep(30)
    if e2exit.read_text().strip() != "0":
        raise RuntimeError("E2 pipeline did not finish successfully")
    lf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} E2_READY_START_E3\n"); lf.flush()
    # Only validation scores exist before the threshold lock. Test is scored after locking.
    run_step("cosine_validation", "score_cosine.py", ["--split", "validation"])
    run_step("nli_validation", "score_nli.py", ["--split", "validation"])
    run_step("select_thresholds", "select_thresholds.py")
    run_step("cosine_test", "score_cosine.py", ["--split", "test"])
    run_step("nli_test", "score_nli.py", ["--split", "test"])
    run_step("cosine_validation_repeat2", "score_cosine.py", ["--split", "validation", "--repeat-id", "2"])
    run_step("cosine_test_repeat2", "score_cosine.py", ["--split", "test", "--repeat-id", "2"])
    run_step("nli_validation_repeat2", "score_nli.py", ["--split", "validation", "--repeat-id", "2"])
    run_step("nli_test_repeat2", "score_nli.py", ["--split", "test", "--repeat-id", "2"])
    run_step("evaluate", "evaluate_e3.py")
    run_step("check_reproducibility", "check_reproducibility_e3.py")
    run_step("build_coverage_audit", "build_coverage_audit.py")
    run_step("compare_m4_e3", "compare_m4_e3.py", ["--m4-dir", "/workspace/trustreview/src/trustreview/scoring_baselines/cosine_nli/m4_probs"])
    run_step("write_provenance", "write_provenance.py")
    lf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} E3_PIPELINE_DONE\n"); lf.flush(); lf.close()
    exitp.write_text("0\n", encoding="utf-8")
    print("E3_PIPELINE_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        with open(LOGS / "night_pipeline.log", "a", encoding="utf-8") as f:
            f.write(err + "\n"); f.flush()
        (E3_ROOT / "results" / "E3_pipeline.exit").write_text("1\n", encoding="utf-8")
        raise
