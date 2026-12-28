# LLM 辅助审计：两个任务的判定与抽检材料生成。
# 任务 quality  从 CSV 抽样（默认：200 条 ORIG 真评审 + 40 条拼接假作注意力检查），判内容一致性 / 质量 / 是否像真人写。
# 任务 construct 读掺半集的 JSONL（每条带 claim 来源标记），判自然度 / 外来内容是否确实跑题 / 有没有构造痕迹。
# 输出：结果 JSONL（增量落盘、可断点续跑）、人工抽检表 CSV（隐藏模型答案）、汇总 JSON。
# 审计模型：官方名称 DeepSeek-V4.1-Flash（调用别名 deepseek-flash）；报告与附录一律写官方名。
# 凭据从 .tools/secrets.env 或环境变量 DEEPSEEK_API_KEY 读，脚本里不写 key。
# 用法示例：
#   python llm_audit.py --task quality --csv <数据集 CSV> --n-real 200 --n-fake 40 --out ../results/audit_quality.jsonl --spotcheck ../results/audit_spotcheck.csv --spotcheck-n 45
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

# 模型命名：官方名称是 DeepSeek-V4.1-Flash；调用时用 API 别名 deepseek-flash。
# 报告、附录、日志里一律写官方名称，结果文件里两个都记（model_api / model_official）。
MODEL_API = "deepseek-flash"
MODEL_OFFICIAL = "DeepSeek-V4.1-Flash"

QUALITY_SYS = "你是同行评审数据质检员。只输出一个 JSON 对象，不要解释、不要 markdown。"

QUALITY_USR = "\n".join([
    "下面是一篇论文的标题与摘要，以及一条针对它的评审意见。请按三个维度判断，并只输出 JSON：",
    '{"content_consistency": "...", "quality": "...", "human_like": "..."}',
    "content_consistency 取值：consistent（内容与该论文一致）/ partial（部分不符）/ inconsistent（明显不符）/ cannot_tell（信息不足，如摘要太短无法判断）",
    "quality 取值：specific（有具体依据与细节）/ generic（泛泛而谈但相关）/ summary_only（基本只复述摘要）/ off_topic（与本文基本无关）/ author_response（更像作者回复而不是评审）",
    "human_like 取值：yes / no / unsure（只依据文本风格判断，不要依据内容对错）",
    "判断依据只来自给出的文本；不要因为评审短就判 inconsistent。",
    "",
    "标题：<<TITLE>>",
    "摘要：<<ABSTRACT>>",
    "评审：<<REVIEW>>",
])

CONSTRUCT_SYS = "你是评审数据构造的质检员。只输出一个 JSON 对象，不要解释、不要 markdown。"

CONSTRUCT_USR = "\n".join([
    "下面是一条**人工构造**的评审：它由同一篇论文的评审 A（原文）与另一条来源的评审 B（外来）按给定比例与方式拼合而成，标记 [A]/[B] 给出每段的来源。",
    "请判断三件事，只输出 JSON：",
    '{"naturalness": "...", "foreign_offtopic": "...", "artifacts": "..."}',
    "naturalness：这条评审整体读起来像不像一条正常评审（natural / slightly_odd / unnatural）",
    "foreign_offtopic：标为 [B] 的内容是否确实与 [A] 的主线不搭（yes / partly / no / na，全是 A 时填 na）",
    "artifacts：有没有明显的机械构造痕迹（none / minor / obvious），例如重复句、断句、语法断裂、段落突转",
    "",
    "构造设定：方式=<<MODE>>，外来比例=<<P>>",
    "评审正文：",
    "<<MARKED_TEXT>>",
])

# 第二套措辞（稳健性对照，T1.7 要求报两次措辞的一致率）：问的是同一组问题、取值域完全相同，
# 只改提问方式与顺序，避免模型对某一套措辞的偏好被当成结论。
QUALITY_USR_V2 = "\n".join([
    "任务：核查一条同行评审意见与它所评论文是否对得上。只输出 JSON，不要其它文字。",
    "需要给出的字段与取值范围：",
    '{"human_like": "...", "quality": "...", "content_consistency": "..."}',
    "human_like：仅从文字风格看，像人写的吗（yes / no / unsure）——不要依据内容对错判断这一项",
    "quality：这条评审属于哪一类（author_response / off_topic / summary_only / generic / specific），"
    "其中 specific 表示给了具体依据与细节，generic 表示泛泛而谈但相关，summary_only 表示基本只复述摘要，"
    "off_topic 表示与本文基本无关，author_response 表示更像作者回复",
    "content_consistency：评审内容与该论文是否一致（cannot_tell / inconsistent / partial / consistent）",
    "注意：摘要太短导致无法判断时填 cannot_tell；评审写得短本身不等于 inconsistent。",
    "",
    "论文标题：<<TITLE>>",
    "论文摘要：<<ABSTRACT>>",
    "待核查的评审：<<REVIEW>>",
])

CONSTRUCT_USR_V2 = "\n".join([
    "任务：质检一条拼合出来的评审。它由原文 A 与外来内容 B 按设定比例拼成，正文里每段以 [A] 或 [B] 开头标明来源。",
    "只输出 JSON，字段与取值如下：",
    '{"artifacts": "...", "foreign_offtopic": "...", "naturalness": "..."}',
    "artifacts：机械构造痕迹（obvious / minor / none）——如重复、断句、语法断裂、话题突转",
    "foreign_offtopic：被标为 [B] 的内容是不是确实跑题（no / partly / yes / na）；整条都是 A 时填 na",
    "naturalness：整条读起来是否像正常评审（unnatural / slightly_odd / natural）",
    "",
    "设定：方式 <<MODE>>；外来比例 <<P>>",
    "正文（逐段带 [A]/[B] 标记）：",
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
                # 推理型模型会先输出思维链（reasoning_content），content 为空说明 max_tokens 不够
                content = (msg.get("content") or "").strip()
                if not content:
                    raise ValueError("content 为空（reasoning 占满 max_tokens=%d）" % self.max_tokens)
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
    # 断点续跑：默认把已判过的行（含报错行）都算完成；--retry-errors 时只把成功行算完成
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
    # 真评审按词数 10 分位分层抽样（方案 §2.5），固定种子；拼假只作注意力检查，随机取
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
    # 用 replace 而不是 format：提示词正文里含 JSON 花括号，format 会把它们当占位符
    tmpl = PHRASINGS[phrasing][0]
    return (tmpl
            .replace("<<TITLE>>", (row.get("title") or "").strip())
            .replace("<<ABSTRACT>>", (row.get("abstract") or "").strip()[:abstract_chars])
            .replace("<<REVIEW>>", (row.get("review") or "").strip()[:review_chars]))


def task_quality(args, judge, done, out_fh):
    rows = sample_quality_rows(args.csv, args.n_real, args.n_fake, args.seed, args.min_words, args.max_words)
    print("抽样 %d 条（真 %d + 假检查 %d）| 措辞 %s" % (len(rows), args.n_real, args.n_fake, args.phrasing))
    def uid_of(row):
        return "q%s_%d" % (args.phrasing, row["_row_id"])
    todo = [r for r in rows if uid_of(r) not in done]
    print("待判 %d 条（已完成 %d 条）" % (len(todo), len(rows) - len(todo)))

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
                print("  完成 %d/%d" % (i, len(todo)))
    return [r for r in rows]


def task_construct(args, judge, done, out_fh):
    rows = []
    for line in open(args.input, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    print("掺半集 %d 条" % len(rows))
    if args.per_cell:
        # 每格抽 per_cell 条（按 uid 排序后等间隔取，保证可复现）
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
        print("按格抽样后 %d 条（每格上限 %d）：%s"
              % (len(rows), args.per_cell,
                 {c: len(v) for c, v in sorted(by_cell.items())}))
    todo = [r for r in rows if ("c%s_%s" % (args.phrasing, r.get("uid"))) not in done]
    print("待判 %d 条 | 措辞 %s" % (len(todo), args.phrasing))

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
                print("  完成 %d/%d" % (i, len(todo)))


def write_spotcheck(results_path, out_path, n, seed, csv_path, phrasing="v1", fake_n=10):
    # 盲表：隐藏模型答案，人工判完再用 spotcheck_merge 算一致率。
    # 结构固定为「真评审 n−fake_n 条 + 注意力检查的拼接假 fake_n 条」，按词数分层抽（层内随机）。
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
        # 按词数分层等间隔取，层内随机起点，保证覆盖短/中/长
        idx = np.linspace(0, len(lst) - 1, take).round().astype(int)
        return [lst[i] for i in sorted(set(idx.tolist()))]
    picked = stratified(real, max(0, n - min(fake_n, len(fake)))) + stratified(fake, min(fake_n, len(fake)))
    rnd.shuffle(picked)
    rows = {}
    for i, r in enumerate(csv.DictReader(open(csv_path, encoding="utf-8-sig"))):
        rows[i] = r
    with open(out_path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        # 隐藏模型答案：只给文本与空的判定列，人工判完再合并算一致率
        w.writerow(["uid", "row_id", "paper_id", "arm", "title", "abstract", "review",
                    "human_content_consistency", "human_quality", "human_human_like", "note"])
        for r in picked:
            src = rows.get(r["row_id"], {})
            w.writerow([r["uid"], r["row_id"], src.get("Paper_id", ""), r.get("arm", ""),
                        src.get("title", ""), src.get("abstract", ""), src.get("review", ""),
                        "", "", "", ""])
    print("抽检表已写出：%s（%d 条 = 真 %d + 拼假 %d，模型答案已隐藏，措辞 %s）"
          % (out_path, len(picked), len([r for r in picked if r.get("arm") == "real"]),
             len([r for r in picked if r.get("arm") == "fake_check"]), phrasing))


def cohen_kappa(a, b):
    # 两串离散判定的一致率与 Cohen's kappa（无 sklearn 依赖）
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
    # 两次措辞（或两个模型）在同一批行上的一致率：按任务与行标识配对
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
        print("没有可配对的行"); return
    fields = ["content_consistency", "quality", "human_like"] if keys[0][0] == "quality" \
        else ["naturalness", "foreign_offtopic", "artifacts"]
    for f in fields:
        a = [A[k].get(f, "") for k in keys]
        b = [B[k].get(f, "") for k in keys]
        out[f] = cohen_kappa(a, b)
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("配对 %d 行 → 一致率与 kappa：" % len(keys))
    for f in fields:
        s = out[f]
        print("  %-20s n=%d 一致率=%s kappa=%s"
              % (f, s["n"], ("%.4f" % s["agreement"]) if s["agreement"] is not None else "-",
                 ("%.4f" % s["kappa"]) if s["kappa"] is not None else "-"))
    print("写出 %s" % out_path)


def task_spotcheck_merge(results_path, filled_csv, out_path, phrasing="v1", detail_out=""):
    # 人工抽检（用户填好的盲表）与模型判定的一致率；detail_out 给逐条对照表（不含评审原文，可入库）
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
    print("盲表 %d 行，配对上 %d 行" % (len(rows), used))
    for f in fields:
        s = out[f]
        print("  %-20s n=%d 一致率=%s kappa=%s"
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
        print("逐条对照表写出 %s（%d 行，不含评审原文）" % (detail_out, len(detail)))
    print("写出 %s" % out_path)


def summarize(results_path, out_path):
    # 同一 uid 可能有多条（重跑报错行会追加），按 uid 去重取最后一条成功记录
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
    print("汇总已写出：%s" % out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["quality", "construct", "spotcheck", "spotcheck-merge",
                                       "agreement", "summary"], required=True)
    ap.add_argument("--csv", default=r"/workspace/trustreview\初次投稿\unpacked\Experiments\MECCH_rebuttal\data\rebu_reviews\dataset0416_rebuttal.csv")
    ap.add_argument("--input", default="", help="construct 任务的掺半集 JSONL")
    ap.add_argument("--out", default="", help="结果 JSONL")
    ap.add_argument("--results", default="", help="spotcheck/summary/agreement 读的结果文件")
    ap.add_argument("--results-b", default="", help="agreement 的第二份结果文件")
    ap.add_argument("--filled", default="", help="人工填好的盲表 CSV（spotcheck-merge 用）")
    ap.add_argument("--detail-out", default="", help="逐条对照表 CSV（spotcheck-merge 用；不含评审原文）")
    ap.add_argument("--summary-out", default="", help="summary/agreement 输出 JSON")
    ap.add_argument("--spotcheck", default="", help="抽检表输出 CSV")
    ap.add_argument("--spotcheck-n", type=int, default=45)
    ap.add_argument("--spotcheck-fake-n", type=int, default=10, help="盲表里注意力检查的拼接假条数")
    ap.add_argument("--phrasing", choices=sorted(PHRASINGS), default="v1", help="提示词措辞版本（v2 用于稳健性对照）")
    ap.add_argument("--per-cell", type=int, default=0, help="construct 任务每格抽多少条（0=全用）")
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
    ap.add_argument("--retry-errors", action="store_true", help="把之前报错的行当成未完成，重跑一遍")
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
    # 本项目只允许用 DeepSeek-V4.1-Flash（调用别名 deepseek-flash），不许用 pro。要改先改这里。
    if model != MODEL_API:
        sys.exit("只允许 %s（官方名 %s，当前 %s）；如需变更请先确认" % (MODEL_API, MODEL_OFFICIAL, model))
    if not key:
        sys.exit("缺少 API key：请放到 .tools/secrets.env 的 DEEPSEEK_API_KEY，或设环境变量")
    print("模型=%s（官方名 %s）| base=%s | max_tokens=%d | 并发=%d"
          % (model, MODEL_OFFICIAL, base, args.max_tokens, args.threads))

    judge = Judge(base, key, model, args.max_tokens, args.retries, args.sleep)
    if not args.out:
        sys.exit("--out 必填")
    done = load_done(args.out, retry_errors=args.retry_errors)
    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as fh:
        if args.task == "quality":
            task_quality(args, judge, done, fh)
        else:
            if not args.input:
                sys.exit("construct 任务需要 --input")
            task_construct(args, judge, done, fh)
    print("用时 %.1f 分钟，共调用 %d 次" % ((time.time() - t0) / 60.0, judge.n_calls))


if __name__ == "__main__":
    main()
