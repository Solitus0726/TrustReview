#!/usr/bin/env python3
import argparse
import hashlib
import urllib.request
from pathlib import Path


COMMIT = "629932bcfa31879b1df1e011e3cd7188aa3b9b46"
URL = "https://raw.githubusercontent.com/jiangshdd/ReviewCritique/{}/data/ReviewCritique.jsonl".format(COMMIT)
EXPECTED = "adc097aa8405738969b61749b55078f5574490e9e2efb9f50955ed78cfe33353"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "inputs" / "ReviewCritique.jsonl"))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        print("downloading", URL)
        with urllib.request.urlopen(URL, timeout=120) as r:
            raw = r.read()
        out.write_bytes(raw)
    raw = out.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != EXPECTED:
        raise ValueError("ReviewCritique SHA256 mismatch: {}".format(got))
    print("ReviewCritique.jsonl OK", len(raw), got)


if __name__ == "__main__":
    main()
