#!/usr/bin/env python3
# Wait for E1 to finish using the GPU, then execute the pre-registered E2 sequence and stop on any failed check.
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

E2_ROOT = Path(__file__).resolve().parents[1]
PAPER_ROOT = E2_ROOT.parent
LOGS = E2_ROOT / "logs"
PY = "/opt/conda/envs/e2/bin/python"
CODE = E2_ROOT / "code"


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
        env["E2_GIT_COMMIT"] = os.environ.get("E2_GIT_COMMIT") or "b681eb95733119daf2aca9e25eb9aa40eb42d7bd"
        rc = subprocess.run(cmd, cwd=str(CODE), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"E2 step failed rc={rc}: {name}")
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "STEP_OK", name, flush=True)


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    exitp = E2_ROOT / "results" / "E2_pipeline.exit"
    if exitp.exists():
        exitp.unlink()
    lf = open(LOGS / "night_pipeline.log", "a", encoding="utf-8")
    lf.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} E2_PIPELINE_WAITING_E1\n"); lf.flush()
    e1exit = PAPER_ROOT / "E1" / "logs" / "postvalidation.exit"
    while not e1exit.exists():
        time.sleep(30)
    if e1exit.read_text().strip() != "0":
        raise RuntimeError("E1 postvalidation did not finish successfully")
    lf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} E1_READY_START_E2\n"); lf.flush()
    run_step("score_validation_primary", "score_alignscore.py", ["--split", "validation"])
    run_step("select_thresholds", "select_thresholds.py")
    run_step("score_test_primary", "score_alignscore.py", ["--split", "test"])
    run_step("score_validation_repeat2", "score_alignscore.py", ["--split", "validation", "--tag", "_repeat2"])
    run_step("score_test_repeat2", "score_alignscore.py", ["--split", "test", "--tag", "_repeat2"])
    run_step("evaluate", "evaluate_e2.py")
    run_step("check_reproducibility", "check_reproducibility.py")
    lf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} E2_PIPELINE_DONE\n"); lf.flush(); lf.close()
    exitp.write_text("0\n", encoding="utf-8")
    print("E2_PIPELINE_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        with open(LOGS / "night_pipeline.log", "a", encoding="utf-8") as f:
            f.write(err + "\n"); f.flush()
        (E2_ROOT / "results" / "E2_pipeline.exit").write_text("1\n", encoding="utf-8")
        raise
