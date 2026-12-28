# 从 data.zip 中按成员抽取 ICLR 2017 / ACL 2017 论文的章节文本，产出 JSONL 与清单。
# 只读 zip 与 CSV，不解压整包；__MACOSX 下的重复副本一律跳过。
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
DEFAULT_CSV = r"/workspace/trustreview\初次投稿\unpacked\Experiments\MECCH_rebuttal\data\rebu_reviews\dataset0416_rebuttal.csv"
DEFAULT_LIST = r"/workspace/trustreview\初次投稿\Small-Sample Experiments\results\small400-sample.txt"
DEFAULT_OUT_DIR = r"/workspace/trustreview\初次投稿\Small-Sample Experiments\code\data\sections"

# Paper_id 前缀 -> zip 内的 venue 目录名
VENUE_DIRS = {"ICLR2017": "iclr_2017", "ACL2017": "acl_2017"}
# 查找 pdf.json 时的 split 优先级（同一数字 id 若多 split 命中，取靠前的）
SPLIT_ORDER = ["train", "dev", "test"]
MEMBER_RE = re.compile(r"^data/(iclr_2017|acl_2017)/(train|dev|test)/parsed_pdfs/(.+)\.pdf\.json$")


def read_paper_list(path):
    # 读小样本清单，保留原顺序、去重、丢弃空行
    ids = []
    seen = set()
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            pid = line.strip()
            if not pid or pid in seen:  # 空行与重复行跳过
                continue
            seen.add(pid)
            ids.append(pid)
    return ids


def build_id_to_stem(csv_path, wanted):
    # 从 CSV 取 Paper_id -> file_source 第一段（拼接假行为 "306.json + 321.json"，只取第一段）
    mapping = {}
    with io.open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "Paper_id" not in reader.fieldnames or "file_source" not in reader.fieldnames:
            raise SystemExit("CSV 缺少 Paper_id / file_source 列：%r" % (reader.fieldnames,))
        for row in reader:
            pid = (row.get("Paper_id") or "").strip()
            if pid not in wanted or pid in mapping:
                continue
            src = (row.get("file_source") or "").strip()
            first = src.split("+")[0].strip()  # 拼接行取第一段
            if first.endswith(".json"):
                first = first[: -len(".json")]
            mapping[pid] = first
    return mapping


def build_zip_index(zf):
    # 扫描 zip 目录，建立 (venue_dir, 数字id) -> member 路径索引；跳过 __MACOSX 与非常规成员
    index = {}
    duplicates = {}
    for name in zf.namelist():
        if name.startswith("__MACOSX/"):  # macOS 资源叉副本，必须跳过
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
            if rank < old_rank:  # 多 split 命中时取优先级更高的
                index[key] = (split, rank, name)
        else:
            index[key] = (split, rank, name)
    return index, duplicates


def clean_text(value):
    # 统一换行与空白，非字符串一律当空
    if not isinstance(value, str):
        return ""
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def extract_sections(meta):
    # 章节取自 metadata.sections（每项 {"heading": str|None, "text": str}），只留有正文的章节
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
            if not text:  # 只保留有正文的章节
                continue
            heading = item.get("heading")
            title = clean_text(heading)
            if not title:
                n_blank_heading += 1  # 标题可为空字符串（原字段可能是 None 或空白）
            sections.append({"title": title, "text": text})
    return sections, n_raw, n_blank_heading


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description="抽取 ICLR/ACL 2017 论文章节文本")
    ap.add_argument("--zip", default=DEFAULT_ZIP)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--paper-list", default=DEFAULT_LIST)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    out_jsonl = os.path.join(args.out_dir, "sections.jsonl")
    out_manifest = os.path.join(args.out_dir, "manifest.json")
    os.makedirs(args.out_dir, exist_ok=True)

    all_ids = read_paper_list(args.paper_list)
    # 只有 ICLR2017_/ACL2017_ 前缀的论文在本 zip 中有对应 venue 目录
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
                stem = num  # CSV 没记录时退回 Paper_id 里的数字
            hit = index.get((venue_dir, stem))
            if hit is None:
                missing.append(pid)
                continue
            if stem != num:  # CSV file_source 的数字与 Paper_id 里的数字不一致时留痕
                stem_mismatch.append("%s(csv=%s)" % (pid, stem))
            split, _rank, member = hit
            split_counts[split] = split_counts.get(split, 0) + 1
            data = json.loads(zf.read(member).decode("utf-8"))
            meta = data.get("metadata") or {}

            sections, n_raw, n_blank_heading = extract_sections(meta)
            raw_sections_total += n_raw
            heading_blank_total += n_blank_heading
            if not sections:  # 无章节时不丢论文，尽量用摘要兜底
                abstract = clean_text(meta.get("abstractText"))
                if abstract:
                    sections = [{"title": "Abstract", "text": abstract}]
                    fallback_ids.append(pid)

            n_words = sum(len(s["text"].split()) for s in sections)
            # 统计源解析噪声：ACL 语料的页边行号会以纯数字行混进正文（未做清洗，仅记录）
            tokens = [t for s in sections for t in s["text"].split()]
            n_num = sum(1 for t in tokens if t.isdigit() and len(t) <= 4)
            key = prefix.replace("2017", "")
            acc = numeric_tokens.setdefault(key, [0, 0])
            acc[0] += len(tokens)
            acc[1] += n_num
            for s in sections:
                if not any(c.isalpha() for c in s["text"]):  # 整节不含字母，多为页边行号残片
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
            headingless_only.append(r["paper_id"])  # 整篇正文挤在一个无标题章节里

    cmd = "D:\\Python\\python.exe extract_sections.py"
    notes = [
        "运行命令（工作目录 %s）：%s" % (os.path.dirname(os.path.abspath(__file__)), cmd),
        "解释器：%s（py%s，仅标准库 zipfile/csv/json/statistics）" % (sys.executable, ".".join(map(str, sys.version_info[:3]))),
        "zip 内成员直接按需读取，未整体解压；已跳过 __MACOSX 下的重复副本。",
        "定位规则：Paper_id 前缀区分 venue（ICLR2017->data/iclr_2017，ACL2017->data/acl_2017），"
        "数字 id 取自 CSV file_source 第一段（拼接行 '306.json + 321.json' 只取前段），"
        "在 {train,dev,test}/parsed_pdfs/<id>.pdf.json 中查找（split 优先级 train>dev>test）。",
        "章节字段：metadata.sections 为 list，每项 {heading, text}；只保留 text 非空（strip 后）的章节，"
        "heading 为 None 或空白时写成空字符串。",
        "词数口径：对每节 text 做空白切分后计数（len(text.split())），未做任何文本清洗（不清除页边行号）。",
        "小样本清单共 %d 行，其中 ICLR2017/ACL2017 前缀 %d 篇为本脚本目标，"
        "其余 %d 篇（NIPS2013 等）不在本 zip 的 ICLR/ACL 目录范围内，已忽略。" % (len(all_ids), len(targets), n_skipped_other),
        "CSV 中无对应行的论文 %d 篇%s。"
        % (len(no_csv_row), ("：" + ", ".join(no_csv_row[:10])) if no_csv_row else ""),
        "Paper_id 数字与 CSV file_source 数字不一致的论文 %d 篇%s。"
        % (len(stem_mismatch), ("：" + ", ".join(stem_mismatch[:10])) if stem_mismatch else ""),
        "无章节但用 metadata.abstractText 兜底为单个 'Abstract' 章节的论文 %d 篇%s。"
        % (len(fallback_ids), ("：" + ", ".join(fallback_ids[:10])) if fallback_ids else ""),
        "兜底后仍无任何正文（sections 为空列表）的论文 %d 篇%s。"
        % (len(zero_len), ("：" + ", ".join(zero_len[:10])) if zero_len else ""),
        "解析出的原始章节条目共 %d 条，其中标题为空（heading 为 None/空白）的 %d 条"
        "（按 venue 计 ICLR %d 条、ACL %d 条）；标题层级没有独立字段，层级以标题文本里的点分编号表示"
        "（如 '3.1 MODEL DESCRIPTION'），需要层级时自行从标题编号解析。"
        % (raw_sections_total, heading_blank_total, blank_title_venue.get("ICLR", 0), blank_title_venue.get("ACL", 0)),
        "ICLR 的空标题首节多为摘要（heading 为 None），ACL 的空标题首节是页边行号残片（纯数字）。",
        "整篇正文挤在单个无标题章节里的论文 %d 篇%s（源解析未识别出任何标题，未做额外切分）。"
        % (len(headingless_only), ("：" + ", ".join(headingless_only)) if headingless_only else ""),
        "解析噪声（未清洗，仅统计）：整节不含字母的纯噪声节 %d 个、共 %d 词；"
        "长度 ≤4 的纯数字 token 占比 %s（ACL 论文的行号被解析进正文是主因，"
        "下游可用 re.sub(r'(?:\\b\\d{1,3}\\b\\s*\\n)+', '\\n', text) 之类的规则清理）。"
        % (noisy_sections, noisy_section_words,
           ", ".join("%s %.1f%%" % (k, 100.0 * v[1] / v[0]) for k, v in sorted(numeric_tokens.items()))),
        "按 split 命中分布：%s。" % json.dumps(split_counts, ensure_ascii=False, sort_keys=True),
        "同一 venue 下同数字 id 命中多个 split 的重复键 %d 个%s。"
        % (len(dup_keys), ("：" + json.dumps(dup_keys, ensure_ascii=False)[:300]) if dup_keys else ""),
        "脚本运行耗时 %.1f 秒。" % (time.time() - t0),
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

    print("==== 抽取摘要 ====")
    print("目标论文（ICLR/ACL 前缀）：%d" % len(targets))
    print("命中：%d" % len(records))
    print("缺失（%d）：%s" % (len(missing), ", ".join(missing) if missing else "无"))
    print("章节总数：%d；每篇分布 min/median/max = %s/%s/%s"
          % (n_sections_total, manifest["sections_per_paper"]["min"],
             manifest["sections_per_paper"]["median"], manifest["sections_per_paper"]["max"]))
    print("词数总量：%d" % n_words_total)
    print("摘要兜底：%d 篇；兜底后仍为空：%d 篇" % (len(fallback_ids), len(zero_len)))
    print("输出 JSONL：%s" % os.path.abspath(out_jsonl))
    print("输出 manifest：%s" % os.path.abspath(out_manifest))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
