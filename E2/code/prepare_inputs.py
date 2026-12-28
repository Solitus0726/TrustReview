#!/usr/bin/env python3
import json
import sys
from pathlib import Path

E2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E2_ROOT.parent))
import baseline_common as bc


def main():
    manifest = bc.ensure_inputs(write=True)
    out = E2_ROOT / "results" / "input_manifest.json"
    bc.write_json(out, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("INPUTS_OK", E2_ROOT / "inputs")


if __name__ == "__main__":
    main()
