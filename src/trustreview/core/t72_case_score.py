# T7.2 case adjudication settlement: combine the manual adjudication results with the blinded control table to compute hit rate and agreement rate.
#
# The two numbers must be reported separately, not mixed:
# * Hit rate = number of items judged "correct" by humans / total items (the only question is "is the indicated location correct")
# * Agreement rate = number of items where the human judgment matches the model detection judgment / total items
# -- the model's judgment is "this one was detected/missed", which is a different thing from "is the location correct".
# Typical counterexample: the model misses the detection but points to the right location (case 2 in this batch); the two numbers diverge in that case.
# n=5 is small, so also report the Wilson 95% interval to avoid writing 5/5 as "100% accurate".
#
# Usage: run from the repository root: D:\Python\python.exe "Full Experiments\code\t72_case_score.py"

import csv
import json
import os

R = os.path.join("Full Experiments", "results")
KEY = os.path.join(".tools", "t72_case_key.tsv")          # Blind control table (not committed)
VERD = os.path.join(R, "t72_case_verdicts.tsv")
OUT = os.path.join(R, "t72_case_score.json")
Z = 1.959963985


def wilson(k, n, z=Z):
    # Wilson score interval: small-sample proportions cannot be reported as point estimates only
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z / d * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return [max(0.0, c - h), min(1.0, c + h)]


def main():
    key = list(csv.DictReader(open(KEY, encoding="utf-8"), delimiter="\t"))
    ver = list(csv.DictReader(open(VERD, encoding="utf-8"), delimiter="\t"))
    assert len(key) == len(ver), 'The number of readings does not match the number of cases'

    rows = []
    for k, v in zip(key, ver):
        assert k["case"] == v["case"], 'Case numbers do not match'
        model_hit = k["verdict_model"] != 'Model missed detection'
        human_ok = v["human_verdict"] == 'for'
        rows.append({
            "case": int(k["case"]), "row_id": int(k["row_id"]),
            "source": k["source"], "prob_fake": float(k["prob_fake"]),
            "verdict_model": k["verdict_model"], "model_detected": model_hit,
            "human_verdict": v["human_verdict"], "human_note": v["human_note"],
            "agree_with_model_on_detection": (model_hit == (v["human_verdict"] == 'for')),
        })

    n = len(rows)
    n_ok = sum(1 for r in rows if r["human_verdict"] == 'for')
    n_agree = sum(1 for r in rows if r["agree_with_model_on_detection"])
    res = {
        "n_cases": n,
        "n_human_correct": n_ok,
        "hit_rate": n_ok / n,
        "hit_rate_wilson95": wilson(n_ok, n),
        "n_agree_with_model": n_agree,
        "agreement_with_model_detection": n_agree / n,
        "agreement_wilson95": wilson(n_agree, n),
        "judge": 'the user themself (single rater, not blind to project background)',
        "question": 'Whether the indicated location is correct (correct / incorrect / unclear)',
        "note": 'The hit rate applies only to "position"; the agreement rate is the proportion where the human judgment and the **model detection judgment** (detected/missed) are the same.'
                'The two are not interchangeable: in Case 2 the model missed the detection but judged the location correctly, so the two numbers diverge.'
                'n=5 is tiny; it must be reported together with the Wilson interval and must not be written as "100% accurate".',
        "rows": rows,
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print('Hit rate %d/%d = %.4f, Wilson 95%% [%.4f, %.4f]'
          % (n_ok, n, res["hit_rate"], *res["hit_rate_wilson95"]))
    print('Agreement rate with model detection verdicts %d/%d = %.4f, Wilson 95%% [%.4f, %.4f]'
          % (n_agree, n, res["agreement_with_model_detection"],
             *res["agreement_wilson95"]))
    print('Write out', OUT)


if __name__ == "__main__":
    main()
