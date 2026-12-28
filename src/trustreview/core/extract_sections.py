# Extract section text of ICLR 2017 / ACL 2017 papers from data.zip by member, producing JSONL and a manifest.
# Read only the zip and CSV, do not extract the whole archive; skip all duplicate copies under __MACOSX.
import argparse
import csv
import io
import json
import os
import re
import statistics
import sys
import time
import zipfile
from datetime import datetime

DEFAULT_ZIP = r"/workspace/trustreview\data.zip"
DEFAULT_CSV = '/workspace/trustreview\\initial_submission\\unpacked\\Experiments\\MECCH_rebuttal\\data\\rebu_reviews\\dataset0416_rebuttal.csv'
DEFAULT_LIST = '/workspace/trustreview\\initial_submission\\Small-Sample Experiments\\results\\small400-sample.txt'
DEFAULT_OUT_DIR = '/workspace/trustreview\\initial_submission\\Small-Sample Experiments\\code\\data\\sections'

# Paper_id prefix -> venue directory name inside the zip
VENUE_DIRS = {"ICLR2017": "iclr_2017", "ACL2017": "acl_2017"}
# Split priority when looking up pdf.json (if the same numeric id matches multiple splits, take the earlier one)
SPLIT_ORDER = ["train", "dev", "test"]
MEMBER_RE = re.compile(r"^data/(iclr_2017|acl_2017)/(train|dev|test)/parsed_pdfs/(.+)\.pdf\.json$")


def read_paper_list(path):
    # Read the small-sample list, keep original order, deduplicate, drop empty lines
    ids = []
    seen = set()
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            pid = line.strip()
            if not pid or pid in seen:  # Skip blank and duplicate lines
                continue
            seen.add(pid)
            ids.append(pid)
    return ids


def build_id_to_stem(csv_path, wanted):
    # Take Paper_id from the CSV -> first segment of file_source (concatenated fake rows look like "306.json + 321.json", take only the first segment)
    mapping = {}
    with io.open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "Paper_id" not in reader.fieldnames or "file_source" not in reader.fieldnames:
            raise SystemExit('CSV missing Paper_id / file_source columns: %r' % (reader.fieldnames,))
        for row in reader:
            pid = (row.get("Paper_id") or "").strip()
            if pid not in wanted or pid in mapping:
                continue
            src = (row.get("file_source") or "").strip()
            first = src.split("+")[0].strip()  # Concatenated row takes the first segment
            if first.endswith(".json"):
                first = first[: -len(".json")]
            mapping[pid] = first
    return mapping


def build_zip_index(zf):
    # Scan the zip directory and build a (venue_dir, numeric id) -> member path index; skip __MACOSX and non-regular members
    index = {}
    duplicates = {}
    for name in zf.namelist():
        if name.startswith("__MACOSX/"):  # macOS resource fork copy, must be skipped
            continue
        m = MEMBER_RE.match(name)
        if not m:
            continue
        venue_dir, split, stem = m.group(1), m.group(2), m.group(3)
        key = (venue_dir, stem)
        rank = SPLIT_ORDER.index(split)
        if key in index:
            old_split, old_rank, old_name = index[key]
            duplicates.setdefault(key, [old_name]).append(name)
            if rank < old_rank:  # When multiple splits match, take the higher-priority one.
                index[key] = (split, rank, name)
        else:
            index[key] = (split, rank, name)
    return index, duplicates


def clean_text(value):
    # Normalize line endings and whitespace; treat non-strings as empty
    if not isinstance(value, str):
        return ""
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def extract_sections(meta):
    # Sections come from metadata.sections (each item {"heading": str|None, "text": str}); keep only sections with body text
    raw = meta.get("sections")
    sections = []
    n_raw = 0
    n_blank_heading = 0
    if isinstance(raw, list):
        for item in raw:
            n_raw += 1
            if not isinstance(item, dict):
                continue
            text = clean_text(item.get("text"))
            if not text:  # Keep only sections that have body text
                continue
            heading = item.get("heading")
            title = clean_text(heading)
            if not title:
                n_blank_heading += 1  # Title may be an empty string (the original field may be None or whitespace).
            sections.append({"title": title, "text": text})
    return sections, n_raw, n_blank_heading


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description='Extract section text of ICLR/ACL 2017 papers')
    ap.add_argument("--zip", default=DEFAULT_ZIP)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--paper-list", default=DEFAULT_LIST)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    out_jsonl = os.path.join(args.out_dir, "sections.jsonl")
    out_manifest = os.path.join(args.out_dir, "manifest.json")
    os.makedirs(args.out_dir, exist_ok=True)

    all_ids = read_paper_list(args.paper_list)
    # Only papers with the ICLR2017_/ACL2017_ prefix have a corresponding venue directory in this zip
    targets = [p for p in all_ids if p.split("_")[0] in VENUE_DIRS]
    n_skipped_other = len(all_ids) - len(targets)

    id_to_stem = build_id_to_stem(args.csv, set(targets))
    missing = []
    no_csv_row = []
    records = []
    fallback_ids = []
    heading_blank_total = 0
    raw_sections_total = 0
    split_counts = {}
    dup_keys = {}
    stem_mismatch = []
    numeric_tokens = {}
    noisy_sections = 0
    noisy_section_words = 0

    with zipfile.ZipFile(args.zip) as zf:
        index, duplicates = build_zip_index(zf)
        dup_keys = {"%s/%s" % k: v for k, v in duplicates.items()}

        for pid in targets:
            prefix, num = pid.split("_", 1)
            venue_dir = VENUE_DIRS[prefix]
            stem = id_to_stem.get(pid)
            if stem is None:
                no_csv_row.append(pid)
                stem = num  # Fall back to the number in Paper_id when the CSV has no record
            hit = index.get((venue_dir, stem))
            if hit is None:
                missing.append(pid)
                continue
            if stem != num:  # Record a trace when the CSV file_source number does not match the number in Paper_id
                stem_mismatch.append("%s(csv=%s)" % (pid, stem))
            split, _rank, member = hit
            split_counts[split] = split_counts.get(split, 0) + 1
            data = json.loads(zf.read(member).decode("utf-8"))
            meta = data.get("metadata") or {}

            sections, n_raw, n_blank_heading = extract_sections(meta)
            raw_sections_total += n_raw
            heading_blank_total += n_blank_heading
            if not sections:  # When there are no sections, do not drop the paper; fall back to the abstract where possible
                abstract = clean_text(meta.get("abstractText"))
                if abstract:
                    sections = [{"title": "Abstract", "text": abstract}]
                    fallback_ids.append(pid)

            n_words = sum(len(s["text"].split()) for s in sections)
            # Measure source-parsing noise: ACL corpus margin line numbers leak into the body as pure-numeric lines (not cleaned, only recorded)
            tokens = [t for s in sections for t in s["text"].split()]
            n_num = sum(1 for t in tokens if t.isdigit() and len(t) <= 4)
            key = prefix.replace("2017", "")
            acc = numeric_tokens.setdefault(key, [0, 0])
            acc[0] += len(tokens)
            acc[1] += n_num
            for s in sections:
                if not any(c.isalpha() for c in s["text"]):  # The section contains no letters and is mostly fragments of margin line numbers
                    noisy_sections += 1
                    noisy_section_words += len(s["text"].split())
            records.append({
                "paper_id": pid,
                "venue": prefix.replace("2017", ""),
                "pdf_json_member": member,
                "n_sections": len(sections),
                "n_words": n_words,
                "sections": sections,
            })

    with io.open(out_jsonl, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    counts = [r["n_sections"] for r in records]
    n_sections_total = sum(counts)
    n_words_total = sum(r["n_words"] for r in records)
    zero_len = [r["paper_id"] for r in records if r["n_sections"] == 0]
    blank_title_venue = {}
    headingless_only = []
    for r in records:
        for s in r["sections"]:
            if s["title"] == "":
                blank_title_venue[r["venue"]] = blank_title_venue.get(r["venue"], 0) + 1
        if r["n_sections"] == 1 and r["sections"][0]["title"] == "":
            headingless_only.append(r["paper_id"])  # The entire body text is crammed into one untitled section

    cmd = "D:\\Python\\python.exe extract_sections.py"
    notes = [
        'Run command (working directory %s): %s' % (os.path.dirname(os.path.abspath(__file__)), cmd),
        'Interpreter: %s (py%s, standard library only: zipfile/csv/json/statistics)' % (sys.executable, ".".join(map(str, sys.version_info[:3]))),
        'zip members are read directly on demand without full extraction; duplicate copies under __MACOSX have been skipped.',
        'Localization rule: Paper_id prefix distinguishes venue (ICLR2017->data/iclr_2017, ACL2017->data/acl_2017),'
        "Numeric id taken from the first segment of CSV file_source (for concatenated rows '306.json + 321.json' only the first segment is used),"
        'Look up in {train,dev,test}/parsed_pdfs/<id>.pdf.json (split priority train>dev>test).',
        'Section fields: metadata.sections is a list, each item {heading, text}; keep only sections whose text is non-empty (after strip),'
        'When heading is None or blank, write an empty string.',
        "Word-count convention: count each section's text after whitespace splitting (len(text.split())), with no text cleaning (margin line numbers not removed).",
        'small-sample list has %d rows, of which %d papers with ICLR2017/ACL2017 prefix are targets of this script,'
        'The remaining %d papers (NIPS2013 etc.) are outside the ICLR/ACL directories of this zip and have been ignored.' % (len(all_ids), len(targets), n_skipped_other),
        'Papers with no corresponding row in CSV: %d papers%s.'
        % (len(no_csv_row), (':' + ", ".join(no_csv_row[:10])) if no_csv_row else ""),
        'Papers where Paper_id number and CSV file_source number disagree: %d%s.'
        % (len(stem_mismatch), (':' + ", ".join(stem_mismatch[:10])) if stem_mismatch else ""),
        "Papers with no sections but falling back to metadata.abstractText as a single 'Abstract' section: %d papers%s."
        % (len(fallback_ids), (':' + ", ".join(fallback_ids[:10])) if fallback_ids else ""),
        'Papers still with no body text after fallback (sections is an empty list): %d%s.'
        % (len(zero_len), (':' + ", ".join(zero_len[:10])) if zero_len else ""),
        'Parsed %d raw section entries in total, of which %d have empty headings (heading is None/blank)'
        '(counted by venue: ICLR %d entries, ACL %d entries); the heading level has no separate field, and the level is represented by the dot-separated numbering in the heading text'
        "(e.g. '3.1 MODEL DESCRIPTION'); parse the hierarchy yourself from the heading numbering."
        % (raw_sections_total, heading_blank_total, blank_title_venue.get("ICLR", 0), blank_title_venue.get("ACL", 0)),
        "ICLR's untitled first section is mostly the abstract (heading is None); ACL's untitled first section is margin line-number fragments (pure digits).",
        'Papers whose entire body is crammed into a single untitled section: %d papers%s (source parsing identified no headings, no extra splitting performed).'
        % (len(headingless_only), (':' + ", ".join(headingless_only)) if headingless_only else ""),
        'Parsing noise (uncleaned, statistics only): %d pure-noise sections containing no letters, %d words in total;'
        'Proportion of pure-numeric tokens of length ≤4: %s (mainly because ACL paper line numbers are parsed into the text,'
        "Downstream can use rules like re.sub(r'(?:\\b\\d{1,3}\\b\\s*\\n)+', '\\n', text) to clean up)."
        % (noisy_sections, noisy_section_words,
           ", ".join("%s %.1f%%" % (k, 100.0 * v[1] / v[0]) for k, v in sorted(numeric_tokens.items()))),
        'Hit distribution by split: %s.' % json.dumps(split_counts, ensure_ascii=False, sort_keys=True),
        'Duplicate keys where the same numeric id under the same venue hits multiple splits: %d%s.'
        % (len(dup_keys), (':' + json.dumps(dup_keys, ensure_ascii=False)[:300]) if dup_keys else ""),
        'Script runtime %.1f seconds.' % (time.time() - t0),
    ]

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": os.path.abspath(__file__),
        "csv": args.csv,
        "paper_list": args.paper_list,
        "n_papers_requested": len(targets),
        "n_papers_found": len(records),
        "missing": missing,
        "n_sections_total": n_sections_total,
        "n_words_total": n_words_total,
        "sections_per_paper": {
            "min": min(counts) if counts else 0,
            "median": statistics.median(counts) if counts else 0,
            "max": max(counts) if counts else 0,
        },
        "notes": notes,
    }
    with io.open(out_manifest, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print('==== Extraction summary ====')
    print('target papers (ICLR/ACL prefix): %d' % len(targets))
    print('Hits: %d' % len(records))
    print('Missing (%d): %s' % (len(missing), ", ".join(missing) if missing else 'None'))
    print('Total sections: %d; per-paper distribution min/median/max = %s/%s/%s'
          % (n_sections_total, manifest["sections_per_paper"]["min"],
             manifest["sections_per_paper"]["median"], manifest["sections_per_paper"]["max"]))
    print('Total word count: %d' % n_words_total)
    print('Abstract fallback: %d papers; still empty after fallback: %d papers' % (len(fallback_ids), len(zero_len)))
    print('Output JSONL: %s' % os.path.abspath(out_jsonl))
    print('Output manifest: %s' % os.path.abspath(out_manifest))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
