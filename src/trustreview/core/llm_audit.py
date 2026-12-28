# LLM-assisted audit: judgments for the two tasks and sampling material generation.
# Task quality samples from the CSV (default: 200 ORIG real reviews + 40 concatenated fakes as an attention check) and judges content consistency / quality / whether it reads like a human wrote it.
# Task construct reads the half-mixed JSONL (each entry carries a claim source tag) and judges naturalness / whether foreign content is actually off-topic / whether there are construction artifacts.
# Output: results JSONL (incremental writes, resumable), manual spot-check CSV (model answers hidden), summary JSON.
# Audit model: official name DeepSeek-V4.1-Flash (call alias deepseek-flash); reports and appendices always use the official name.
# Read credentials from .tools/secrets.env or the DEEPSEEK_API_KEY environment variable; do not hardcode the key in the script.
# Usage example:
# python llm_audit.py --task quality --csv <dataset CSV> --n-real 200 --n-fake 40 --out ../results/audit_quality.jsonl --spotcheck ../results/audit_spotcheck.csv --spotcheck-n 45
#   python llm_audit.py --task construct --input ../results/graded_mix.jsonl --out ../results/audit_construct.jsonl

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import numpy as np
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SECRETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".tools", "secrets.env")

# Model naming: the official name is DeepSeek-V4.1-Flash; the API alias used for calls is deepseek-flash.
# Use the official name in reports, appendices and logs; record both in result files (model_api / model_official).
MODEL_API = "deepseek-flash"
MODEL_OFFICIAL = "DeepSeek-V4.1-Flash"

QUALITY_SYS = 'You are a peer-review data quality inspector. Output only a JSON object, no explanation, no markdown.'

QUALITY_USR = "\n".join([
    "Below is a paper's title and abstract, and a review comment on it. Please judge along three dimensions and output only JSON:",
    '{"content_consistency": "...", "quality": "...", "human_like": "..."}',
    'content_consistency values: consistent (content matches the paper) / partial (partially inconsistent) / inconsistent (clearly inconsistent) / cannot_tell (insufficient information, e.g. abstract too short to judge)',
    'quality values: specific (has concrete evidence and details) / generic (vague but relevant) / summary_only (basically only restates the abstract) / off_topic (basically unrelated to this paper) / author_response (more like an author reply than a review)',
    'human_like values: yes / no / unsure (judge only by text style, not by whether the content is right or wrong)',
    'The basis for the judgment comes only from the given text; do not judge inconsistent just because the review is short.',
    "",
    'Title: <<TITLE>>',
    'Abstract: <<ABSTRACT>>',
    'Review: <<REVIEW>>',
])

CONSTRUCT_SYS = 'You are a quality inspector for review data construction. Output only a JSON object, no explanation, no markdown.'

CONSTRUCT_USR = "\n".join([
    'Below is a **manually constructed** review: it is assembled from review A (original) of the same paper and review B (external) from another source according to a given ratio and method, with [A]/[B] marking the source of each paragraph.',
    'Please judge three things and output only JSON:',
    '{"naturalness": "...", "foreign_offtopic": "...", "artifacts": "..."}',
    'naturalness: whether this review as a whole reads like a normal review (natural / slightly_odd / unnatural)',
    'foreign_offtopic: whether the content marked [B] is indeed off the main line of [A] (yes / partly / no / na; fill na when all are A)',
    'artifacts: whether there are obvious signs of mechanical construction (none / minor / obvious), e.g. repeated sentences, broken sentences, grammatical breaks, abrupt paragraph transitions',
    "",
    'Construction settings: mode=<<MODE>>, foreign ratio=<<P>>',
    'Review body:',
    "<<MARKED_TEXT>>",
])

# Second wording set (robustness control; T1.7 requires reporting agreement between the two wordings): asks the same questions with an identical value domain
# Change only the question wording and order, so the model's preference for one phrasing is not taken as a conclusion.
QUALITY_USR_V2 = "\n".join([
    'Task: check whether a peer-review comment matches the paper it reviews. Output only JSON, no other text.',
    'Fields to be provided and their value ranges:',
    '{"human_like": "...", "quality": "...", "content_consistency": "..."}',
    'human_like: judging only from text style, does it look human-written (yes / no / unsure) — do not judge this item by whether the content is right or wrong',
    'quality: which category this review belongs to (author_response / off_topic / summary_only / generic / specific),'
    'where specific means concrete evidence and details were given, generic means vague but relevant, summary_only means basically only restating the abstract,'
    'off_topic means basically unrelated to this paper, author_response means more like an author response',
    'content_consistency: whether the review content is consistent with the paper (cannot_tell / inconsistent / partial / consistent)',
    'Note: fill cannot_tell when the abstract is too short to judge; a short review by itself does not equal inconsistent.',
    "",
    'Paper title: <<TITLE>>',
    'Paper abstract: <<ABSTRACT>>',
    'Review pending verification: <<REVIEW>>',
])

CONSTRUCT_USR_V2 = "\n".join([
    'Task: quality-check a spliced review. It is formed by splicing original text A and foreign content B at a set ratio, and each paragraph in the body is prefixed with [A] or [B] to indicate its source.',
    'Output only JSON, with fields and values as follows:',
    '{"artifacts": "...", "foreign_offtopic": "...", "naturalness": "..."}',
    'artifacts: signs of mechanical construction (obvious / minor / none) — such as repetition, broken sentences, grammatical breaks, abrupt topic shifts',
    'foreign_offtopic: whether the content marked [B] is indeed off-topic (no / partly / yes / na); fill na when the whole item is A',
    'naturalness: whether the whole item reads like a normal review (unnatural / slightly_odd / natural)',
    "",
    'Setting: mode <<MODE>>; foreign ratio <<P>>',
    'Main text (paragraph by paragraph with [A]/[B] markers):',
    "<<MARKED_TEXT>>",
])

PHRASINGS = {"v1": (QUALITY_USR, CONSTRUCT_USR), "v2": (QUALITY_USR_V2, CONSTRUCT_USR_V2)}

ENUMS = {
    "content_consistency": ["consistent", "partial", "inconsistent", "cannot_tell"],
    "quality": ["specific", "generic", "summary_only", "off_topic", "author_response"],
    "human_like": ["yes", "no", "unsure"],
    "naturalness": ["natural", "slightly_odd", "unnatural"],
    "foreign_offtopic": ["yes", "partly", "no", "na"],
    "artifacts": ["none", "minor", "obvious"],
}


def load_env(path):
    env = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8-sig"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def prompt_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class Judge:
    def __init__(self, base, key, model, max_tokens, retries, sleep):
        self.base, self.key, self.model = base.rstrip("/"), key, model
        self.max_tokens, self.retries, self.sleep = max_tokens, retries, sleep
        self.lock = threading.Lock()
        self.n_calls = 0

    def chat(self, system, user):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        last = None
        for attempt in range(self.retries):
            req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode())
            req.add_header("Authorization", "Bearer " + self.key)
            req.add_header("Content-Type", "application/json")
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    d = json.loads(resp.read().decode())
                with self.lock:
                    self.n_calls += 1
                msg = d["choices"][0]["message"]
                # Reasoning models output a chain of thought first (reasoning_content); an empty content means max_tokens is too small
                content = (msg.get("content") or "").strip()
                if not content:
                    raise ValueError('content is empty (reasoning fills max_tokens=%d)' % self.max_tokens)
                return json.loads(content), d.get("usage", {}), None
            except Exception as e:
                last = "%s: %s" % (type(e).__name__, e)
                time.sleep(self.sleep * (attempt + 1))
        return None, {}, last


def parse_answer(raw, fields):
    out = {}
    for f in fields:
        v = str(raw.get(f, "")).strip().lower().replace("-", "_").replace(" ", "_")
        out[f] = v if v in ENUMS[f] else "invalid"
    return out


def load_done(path, retry_errors=False):
    # Resume from checkpoint: by default all judged rows (including errored rows) count as done; with --retry-errors only successful rows count as done
    done = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if retry_errors and rec.get("error"):
                continue
            done[rec["uid"]] = rec
    return done


def sample_quality_rows(csv_path, n_real, n_fake, seed, min_words, max_words, stratify=True):
    # True reviews are stratified-sampled by word-count decile (plan §2.5) with a fixed seed; concatenated fakes are only for the attention check and are sampled randomly
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    for i, r in enumerate(rows):
        r["_row_id"] = i
    real = [r for r in rows if str(r["label"]).strip() in ("0", "0.0") and r["source"] == "original_review"
            and min_words <= len(r["review"].split()) <= max_words]
    fake = [r for r in rows if str(r["label"]).strip() in ("1", "1.0") and r["source"] == "concatenate"]
    rnd = random.Random(seed)
    if stratify and len(real) > n_real:
        wc = np.array([len(r["review"].split()) for r in real], dtype=float)
        edges = np.quantile(wc, np.linspace(0, 1, 11))[1:-1]
        bins = np.digitize(wc, edges)
        per = n_real // 10
        picked_idx = []
        for b in range(10):
            idx = [i for i in range(len(real)) if bins[i] == b]
            rnd.shuffle(idx)
            picked_idx += idx[:per]
        left = [i for i in range(len(real)) if i not in set(picked_idx)]
        rnd.shuffle(left)
        picked_idx += left[:max(0, n_real - len(picked_idx))]
        real_pick = [real[i] for i in sorted(picked_idx)]
    else:
        rnd.shuffle(real)
        real_pick = real[:n_real]
    rnd.shuffle(fake)
    picked = [dict(r, _arm="real") for r in real_pick] + [dict(r, _arm="fake_check") for r in fake[:n_fake]]
    rnd.shuffle(picked)
    return picked


def build_quality_prompt(row, abstract_chars, review_chars, phrasing="v1"):
    # Use replace instead of format: the prompt body contains JSON braces, which format would treat as placeholders
    tmpl = PHRASINGS[phrasing][0]
    return (tmpl
            .replace("<<TITLE>>", (row.get("title") or "").strip())
            .replace("<<ABSTRACT>>", (row.get("abstract") or "").strip()[:abstract_chars])
            .replace("<<REVIEW>>", (row.get("review") or "").strip()[:review_chars]))


def task_quality(args, judge, done, out_fh):
    rows = sample_quality_rows(args.csv, args.n_real, args.n_fake, args.seed, args.min_words, args.max_words)
    print('Sampled %d items (real %d + fake check %d) | wording %s' % (len(rows), args.n_real, args.n_fake, args.phrasing))
    def uid_of(row):
        return "q%s_%d" % (args.phrasing, row["_row_id"])
    todo = [r for r in rows if uid_of(r) not in done]
    print('Pending judgment %d items (completed %d items)' % (len(todo), len(rows) - len(todo)))

    def work(row):
        uid = uid_of(row)
        user = build_quality_prompt(row, args.abstract_chars, args.review_chars, args.phrasing)
        ans, usage, err = judge.chat(QUALITY_SYS, user)
        rec = {"uid": uid, "task": "quality", "phrasing": args.phrasing,
               "row_id": row["_row_id"], "paper_id": row["Paper_id"],
               "arm": row["_arm"], "source": row["source"], "n_words": len(row["review"].split()),
               "model": judge.model, "model_api": MODEL_API, "model_official": MODEL_OFFICIAL,
               "prompt_sha": prompt_hash(QUALITY_SYS + user),
               "usage": usage, "error": err}
        if ans is not None:
            rec.update(parse_answer(ans, ["content_consistency", "quality", "human_like"]))
            rec["raw"] = ans
        return rec

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        for i, rec in enumerate(ex.map(work, todo), 1):
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_fh.flush()
            if i % 20 == 0 or i == len(todo):
                print('  Completed %d/%d' % (i, len(todo)))
    return [r for r in rows]


def task_construct(args, judge, done, out_fh):
    rows = []
    for line in open(args.input, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    print('Half-mixed set %d entries' % len(rows))
    if args.per_cell:
        # Sample per_cell items per cell (sort by uid, then take at equal intervals for reproducibility)
        by_cell = {}
        for r in rows:
            by_cell.setdefault(str(r.get("cell")), []).append(r)
        picked = []
        for cell in sorted(by_cell):
            lst = sorted(by_cell[cell], key=lambda r: str(r.get("uid")))
            if len(lst) <= args.per_cell:
                picked += lst
            else:
                idx = np.linspace(0, len(lst) - 1, args.per_cell).round().astype(int)
                picked += [lst[i] for i in sorted(set(idx.tolist()))]
        rows = picked
        print('After sampling by cell, %d entries (per-cell cap %d): %s'
              % (len(rows), args.per_cell,
                 {c: len(v) for c, v in sorted(by_cell.items())}))
    todo = [r for r in rows if ("c%s_%s" % (args.phrasing, r.get("uid"))) not in done]
    print('Pending judgment %d items | wording %s' % (len(todo), args.phrasing))

    def marked_text(row):
        parts = []
        for c in row.get("claims", []):
            tag = "[B]" if str(c.get("source", "A")).upper() == "B" else "[A]"
            parts.append("%s %s" % (tag, c.get("text", "")))
        return "\n".join(parts)

    def work(row):
        uid = "c%s_%s" % (args.phrasing, row["uid"])
        tmpl = PHRASINGS[args.phrasing][1]
        user = (tmpl.replace("<<MODE>>", str(row.get("mode", "?")))
                .replace("<<P>>", str(row.get("p", "?")))
                .replace("<<MARKED_TEXT>>", marked_text(row)))
        ans, usage, err = judge.chat(CONSTRUCT_SYS, user)
        rec = {"uid": uid, "task": "construct", "phrasing": args.phrasing,
               "cell": row.get("cell"), "mode": row.get("mode"), "p": row.get("p"),
               "base_id": row.get("base_id"), "donor_id": row.get("donor_id"),
               "k_replaced": row.get("k_replaced"), "n_claim_base": row.get("n_claim_base"),
               "model": judge.model, "model_api": MODEL_API,
               "model_official": MODEL_OFFICIAL, "prompt_sha": prompt_hash(CONSTRUCT_SYS + user),
               "usage": usage, "error": err}
        if ans is not None:
            rec.update(parse_answer(ans, ["naturalness", "foreign_offtopic", "artifacts"]))
            rec["raw"] = ans
        return rec

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        for i, rec in enumerate(ex.map(work, todo), 1):
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_fh.flush()
            if i % 20 == 0 or i == len(todo):
                print('  Completed %d/%d' % (i, len(todo)))


def write_spotcheck(results_path, out_path, n, seed, csv_path, phrasing="v1", fake_n=10):
    # Blind table: hide model answers, have a human label them, then compute agreement with spotcheck_merge.
    # Fixed structure: n−fake_n true reviews + fake_n concatenated fakes for the attention check, stratified-sampled by word count (random within stratum).
    recs = [json.loads(l) for l in open(results_path, encoding="utf-8") if l.strip()]
    recs = [r for r in recs if r.get("task") == "quality" and not r.get("error")
            and r.get("phrasing", "v1") == phrasing]
    rnd = random.Random(seed)
    real = [r for r in recs if r.get("arm") == "real"]
    fake = [r for r in recs if r.get("arm") == "fake_check"]
    for lst in (real, fake):
        lst.sort(key=lambda r: r["n_words"])
    def stratified(lst, take):
        if take >= len(lst):
            return list(lst)
        # Stratified equal-interval sampling by word count, with a random start within each stratum, to cover short/medium/long
        idx = np.linspace(0, len(lst) - 1, take).round().astype(int)
        return [lst[i] for i in sorted(set(idx.tolist()))]
    picked = stratified(real, max(0, n - min(fake_n, len(fake)))) + stratified(fake, min(fake_n, len(fake)))
    rnd.shuffle(picked)
    rows = {}
    for i, r in enumerate(csv.DictReader(open(csv_path, encoding="utf-8-sig"))):
        rows[i] = r
    with open(out_path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        # Hidden model answers: only the text and an empty label column; merge after manual labeling to compute agreement
        w.writerow(["uid", "row_id", "paper_id", "arm", "title", "abstract", "review",
                    "human_content_consistency", "human_quality", "human_human_like", "note"])
        for r in picked:
            src = rows.get(r["row_id"], {})
            w.writerow([r["uid"], r["row_id"], src.get("Paper_id", ""), r.get("arm", ""),
                        src.get("title", ""), src.get("abstract", ""), src.get("review", ""),
                        "", "", "", ""])
    print('Spot-check table written: %s (%d items = real %d + spliced fake %d, model answers hidden, wording %s)'
          % (out_path, len(picked), len([r for r in picked if r.get("arm") == "real"]),
             len([r for r in picked if r.get("arm") == "fake_check"]), phrasing))


def cohen_kappa(a, b):
    # Agreement rate and Cohen's kappa for the two discrete decision strings (no sklearn dependency)
    pairs = [(x, y) for x, y in zip(a, b) if x and y and x != "invalid" and y != "invalid"]
    if not pairs:
        return {"n": 0, "agreement": None, "kappa": None}
    n = len(pairs)
    po = sum(1 for x, y in pairs if x == y) / n
    labels = sorted({x for x, _ in pairs} | {y for _, y in pairs})
    pe = 0.0
    for l in labels:
        pe += (sum(1 for x, _ in pairs if x == l) / n) * (sum(1 for _, y in pairs if y == l) / n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else None
    return {"n": n, "agreement": po, "kappa": kappa,
            "labels": labels,
            "confusion": {"%s|%s" % (x, y): sum(1 for p, q in pairs if p == x and q == y)
                          for x in labels for y in labels}}


def task_agreement(path_a, path_b, out_path):
    # Agreement rate between two phrasings (or two models) on the same rows: paired by task and row ID
    def load(path):
        d = {}
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error"):
                continue
            key = ("quality", r.get("row_id")) if r.get("task") == "quality" \
                else ("construct", r.get("cell"), r.get("base_id"))
            d[key] = r
        return d
    A, B = load(path_a), load(path_b)
    keys = sorted(set(A) & set(B), key=str)
    out = {"n_paired": len(keys), "file_a": path_a, "file_b": path_b}
    if not keys:
        json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print('No pairable rows'); return
    fields = ["content_consistency", "quality", "human_like"] if keys[0][0] == "quality" \
        else ["naturalness", "foreign_offtopic", "artifacts"]
    for f in fields:
        a = [A[k].get(f, "") for k in keys]
        b = [B[k].get(f, "") for k in keys]
        out[f] = cohen_kappa(a, b)
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print('Paired %d rows → agreement rate and kappa:' % len(keys))
    for f in fields:
        s = out[f]
        print('  %-20s n=%d agreement=%s kappa=%s'
              % (f, s["n"], ("%.4f" % s["agreement"]) if s["agreement"] is not None else "-",
                 ("%.4f" % s["kappa"]) if s["kappa"] is not None else "-"))
    print('Write out %s' % out_path)


def task_spotcheck_merge(results_path, filled_csv, out_path, phrasing="v1", detail_out=""):
    # Agreement rate between manual spot checks (the blind table filled in by the user) and model judgments; detail_out gives a per-item comparison table (no review text, safe to store)
    recs = {}
    for line in open(results_path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("task") == "quality" and r.get("phrasing", "v1") == phrasing and not r.get("error"):
            recs[r["uid"]] = r
    rows = list(csv.DictReader(open(filled_csv, encoding="utf-8-sig")))
    fields = ["content_consistency", "quality", "human_like"]
    pairs = {f: [] for f in fields}
    detail = []
    used = 0
    for r in rows:
        uid = r.get("uid")
        if uid not in recs:
            continue
        used += 1
        rec = {"label": r.get("label", ""), "uid": uid, "row_id": r.get("row_id", ""),
               "paper_id": r.get("paper_id", ""), "note": (r.get("note") or "").replace("\n", " ")}
        diff = []
        for f in fields:
            h = (r.get("human_%s" % f) or "").strip().lower()
            m = recs[uid].get(f, "")
            pairs[f].append((m, h))
            rec["human_" + f] = h
            rec["model_" + f] = m
            if h and h != m:
                diff.append(f)
        rec["n_diff"] = len(diff)
        rec["diff_fields"] = ",".join(diff)
        detail.append(rec)
    out = {"n_sheet_rows": len(rows), "n_joined": used, "model_phrasing": phrasing}
    for f, ps in pairs.items():
        out[f] = cohen_kappa([x for x, _ in ps], [y for _, y in ps])
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print('blind table %d rows, paired %d rows' % (len(rows), used))
    for f in fields:
        s = out[f]
        print('  %-20s n=%d agreement=%s kappa=%s'
              % (f, s["n"], ("%.4f" % s["agreement"]) if s["agreement"] is not None else "-",
                 ("%.4f" % s["kappa"]) if s["kappa"] is not None else "-"))
    if detail_out:
        keys = ["label", "uid", "row_id", "paper_id"] + \
               [k for f in fields for k in ("human_" + f, "model_" + f)] + ["n_diff", "diff_fields", "note"]
        with open(detail_out, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for rec in sorted(detail, key=lambda x: x["label"]):
                w.writerow({k: rec.get(k, "") for k in keys})
        print('Row-by-row comparison table written to %s (%d rows, excludes review original text)' % (detail_out, len(detail)))
    print('Write out %s' % out_path)


def summarize(results_path, out_path):
    # The same uid may appear multiple times (error lines from reruns are appended); deduplicate by uid and take the last successful record
    recs = [json.loads(l) for l in open(results_path, encoding="utf-8") if l.strip()]
    by_uid = {}
    for r in recs:
        prev = by_uid.get(r.get("uid"))
        if prev is None or (prev.get("error") and not r.get("error")):
            by_uid[r.get("uid")] = r
    recs = list(by_uid.values())
    ok = [r for r in recs if not r.get("error")]
    summary = {"n_total": len(recs), "n_ok": len(ok), "n_error": len(recs) - len(ok),
               "model_api": ok[0].get("model_api") if ok else None,
               "model_official": ok[0].get("model_official") if ok else None,
               "prompt_sha": ok[0]["prompt_sha"] if ok else None,
               "tokens": {"in": sum(r.get("usage", {}).get("prompt_tokens", 0) for r in ok),
                          "out": sum(r.get("usage", {}).get("completion_tokens", 0) for r in ok)}}
    for field in ENUMS:
        vals = [r[field] for r in ok if field in r]
        if vals:
            dist = {}
            for v in vals:
                dist[v] = dist.get(v, 0) + 1
            summary[field] = dist
            if field in ("content_consistency", "quality", "human_like"):
                for arm in sorted({r["arm"] for r in ok if field in r}):
                    sub = [r[field] for r in ok if r.get("arm") == arm and field in r]
                    d2 = {}
                    for v in sub:
                        d2[v] = d2.get(v, 0) + 1
                    summary["%s_by_%s" % (field, arm)] = d2
    json.dump(summary, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Summary written: %s' % out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["quality", "construct", "spotcheck", "spotcheck-merge",
                                       "agreement", "summary"], required=True)
    ap.add_argument("--csv", default='/workspace/trustreview\\initial_submission\\unpacked\\Experiments\\MECCH_rebuttal\\data\\rebu_reviews\\dataset0416_rebuttal.csv')
    ap.add_argument("--input", default="", help='the mixed-half set JSONL for the construct task')
    ap.add_argument("--out", default="", help='Result JSONL')
    ap.add_argument("--results", default="", help='result files read by spotcheck/summary/agreement')
    ap.add_argument("--results-b", default="", help='the second result file for agreement')
    ap.add_argument("--filled", default="", help='Manually filled blind table CSV (for spotcheck-merge)')
    ap.add_argument("--detail-out", default="", help='Row-by-row comparison table CSV (for spotcheck-merge; excludes review original text)')
    ap.add_argument("--summary-out", default="", help='summary/agreement output JSON')
    ap.add_argument("--spotcheck", default="", help='Spot-check table output CSV')
    ap.add_argument("--spotcheck-n", type=int, default=45)
    ap.add_argument("--spotcheck-fake-n", type=int, default=10, help="number of concatenated fake entries in the blind table's attention check")
    ap.add_argument("--phrasing", choices=sorted(PHRASINGS), default="v1", help='Prompt wording version (v2 used for robustness comparison)')
    ap.add_argument("--per-cell", type=int, default=0, help='how many items to sample per cell for the construct task (0=use all)')
    ap.add_argument("--n-real", type=int, default=200)
    ap.add_argument("--n-fake", type=int, default=40)
    ap.add_argument("--min-words", type=int, default=100)
    ap.add_argument("--max-words", type=int, default=1200)
    ap.add_argument("--abstract-chars", type=int, default=1500)
    ap.add_argument("--review-chars", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model", default="")
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--sleep", type=float, default=2.0)
    ap.add_argument("--retry-errors", action="store_true", help='Treat the previously errored lines as incomplete and rerun them')
    args = ap.parse_args()

    if args.task == "spotcheck":
        write_spotcheck(args.results, args.spotcheck, args.spotcheck_n, args.seed, args.csv,
                        phrasing=args.phrasing, fake_n=args.spotcheck_fake_n)
        return
    if args.task == "spotcheck-merge":
        task_spotcheck_merge(args.results, args.filled,
                             args.summary_out or (args.filled + ".agreement.json"),
                             phrasing=args.phrasing, detail_out=args.detail_out)
        return
    if args.task == "agreement":
        task_agreement(args.results, args.results_b,
                       args.summary_out or (args.results + ".agreement.json"))
        return
    if args.task == "summary":
        summarize(args.results, args.summary_out or (args.results + ".summary.json"))
        return

    env = load_env(SECRETS)
    key = env.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
    base = env.get("DEEPSEEK_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    model = args.model or env.get("DEEPSEEK_MODEL") or MODEL_API
    # This project only allows DeepSeek-V4.1-Flash (call alias deepseek-flash); pro is not allowed. Change it here first.
    if model != MODEL_API:
        sys.exit('Only %s is allowed (official name %s, current %s); if a change is needed, please confirm first' % (MODEL_API, MODEL_OFFICIAL, model))
    if not key:
        sys.exit('Missing API key: please put it in DEEPSEEK_API_KEY in .tools/secrets.env, or set the environment variable')
    print('Model=%s (official name %s) | base=%s | max_tokens=%d | concurrency=%d'
          % (model, MODEL_OFFICIAL, base, args.max_tokens, args.threads))

    judge = Judge(base, key, model, args.max_tokens, args.retries, args.sleep)
    if not args.out:
        sys.exit('--out is required')
    done = load_done(args.out, retry_errors=args.retry_errors)
    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as fh:
        if args.task == "quality":
            task_quality(args, judge, done, fh)
        else:
            if not args.input:
                sys.exit('the construct task requires --input')
            task_construct(args, judge, done, fh)
    print('took %.1f minutes, %d calls in total' % ((time.time() - t0) / 60.0, judge.n_calls))


if __name__ == "__main__":
    main()
