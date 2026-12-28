# Generate the manual spot-check form page (HTML, single file, works offline, keyboard-first) and a blank template.
# Purpose: change the 45-row blind table from "read long text in Excel + dropdown" to "side-by-side reading + one-click verdict + auto-advance to the next row".
# Also fix two problems in the original table: 1 remove the `arm` column (it leaks which 10 rows are the fabricated attention-check rows);
# 2 Shuffle row order and relabel to S01...; the real uid is still kept in the table for pairing with --task spotcheck-merge.
# Usage (local, working dir /workspace/trustreview):
#   python "Full Experiments/code/make_spotcheck_form.py" \
#       --csv "Full Experiments/results/audit_spotcheck.csv" \
#       --out_html "Full Experiments/results/audit_spotcheck_form.html" \
#       --out_csv "Full Experiments/results/audit_spotcheck_v2.csv" \
#       --key ".tools/spotcheck_key.csv" --seed 0

import argparse
import csv
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_html", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--key", default="", help='uid → arm lookup table, kept in .tools and not committed, to maintain blinding')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle", type=int, default=1)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8-sig")))
    if args.shuffle:
        random.Random(args.seed).shuffle(rows)
    items = []
    for i, r in enumerate(rows, 1):
        items.append({"label": "S%02d" % i, "uid": r["uid"], "row_id": r["row_id"],
                      "paper_id": r["paper_id"], "title": r.get("title", ""),
                      "abstract": r.get("abstract", ""), "review": r.get("review", "")})

    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", data).replace("__N__", str(len(items)))
    os.makedirs(os.path.dirname(os.path.abspath(args.out_html)), exist_ok=True)
    with open(args.out_html, "w", encoding="utf-8") as fh:
        fh.write(html)

    with open(args.out_csv, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "uid", "row_id", "paper_id", "human_content_consistency",
                    "human_quality", "human_human_like", "note"])
        for it in items:
            w.writerow([it["label"], it["uid"], it["row_id"], it["paper_id"], "", "", "", ""])

    if args.key:
        os.makedirs(os.path.dirname(os.path.abspath(args.key)), exist_ok=True)
        with open(args.key, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["label", "uid", "arm"])
            src = {r["uid"]: r.get("arm", "") for r in rows}
            for it in items:
                w.writerow([it["label"], it["uid"], src.get(it["uid"], "")])
    print('Write out form-filling page %s (%d entries)' % (os.path.abspath(args.out_html), len(items)))
    print('Write out blank template %s' % os.path.abspath(args.out_csv))
    if args.key:
        print('Write out blinded control table %s (not stored in the repository, used only for post-hoc stratified statistics)' % os.path.abspath(args.key))


TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>Review Blind Table Spot Check (__N__ items)</title>
<style>
 :root { --fg:#1b1f23; --muted:#6a737d; --line:#dfe3e8; --bg:#f6f8fa; --acc:#1a73e8; --ok:#0f9d58; }
 * { box-sizing: border-box; }
 body { margin:0; font:14px/1.55 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif; color:var(--fg); background:var(--bg); }
 header { position:sticky; top:0; background:#fff; border-bottom:1px solid var(--line); padding:8px 14px; z-index:5; }
 .bar { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
 .bar b { font-size:15px; }
 .prog { flex:1; height:8px; background:#e8eaed; border-radius:4px; overflow:hidden; min-width:120px; }
 .prog > i { display:block; height:100%; width:0; background:var(--ok); }
 .hint { color:var(--muted); font-size:12px; }
 .grid { display:grid; grid-template-columns: minmax(320px, 1fr) minmax(360px, 1.15fr); gap:12px; padding:12px; max-width:1500px; margin:0 auto; }
 .card { background:#fff; border:1px solid var(--line); border-radius:8px; padding:12px 14px; }
 .card h2 { margin:0 0 6px; font-size:15px; }
 .pane { max-height:44vh; overflow:auto; white-space:pre-wrap; }
 .pane.small { max-height:30vh; }
 .meta { color:var(--muted); font-size:12px; margin-bottom:6px; }
 .q { margin:10px 0 0; }
 .q .lab { font-weight:600; margin-bottom:4px; }
 .q .lab small { font-weight:400; color:var(--muted); }
 .opts { display:flex; flex-wrap:wrap; gap:6px; }
 .opt { border:1px solid var(--line); border-radius:999px; padding:3px 10px; cursor:pointer; user-select:none; background:#fff; }
 .opt:hover { border-color:var(--acc); }
 .opt.sel { background:var(--acc); color:#fff; border-color:var(--acc); }
 .opt kbd { font:inherit; opacity:.65; margin-right:4px; }
 textarea { width:100%; min-height:44px; border:1px solid var(--line); border-radius:6px; padding:6px; font:inherit; }
 .row { display:flex; gap:8px; align-items:center; margin-top:10px; flex-wrap:wrap; }
 button { border:1px solid var(--line); background:#fff; border-radius:6px; padding:6px 12px; cursor:pointer; font:inherit; }
 button.primary { background:var(--acc); color:#fff; border-color:var(--acc); }
 button:disabled { opacity:.45; cursor:default; }
 details { margin:12px; background:#fff; border:1px solid var(--line); border-radius:8px; padding:8px 14px; max-width:1500px; }
 summary { cursor:pointer; font-weight:600; }
 table.rub { border-collapse:collapse; width:100%; margin:8px 0; font-size:13px; }
 table.rub th, table.rub td { border:1px solid var(--line); padding:4px 8px; text-align:left; vertical-align:top; }
 #csvout { width:100%; min-height:90px; font:12px/1.4 ui-monospace,Consolas,monospace; }
 .pill { display:inline-block; background:#eef3fd; color:var(--acc); border-radius:4px; padding:1px 6px; font-size:12px; }
</style></head><body>
<header>
 <div class="bar">
  <b id="pos">S01 / __N__</b>
  <span class="pill" id="cnt">Completed 0</span>
  <span class="prog"><i id="pbar"></i></span>
  <span class="hint">1-4 consistency · Q W E R T quality · Z X C human-like · ←/→ page · Enter next · N note</span>
  <label class="hint"><input type="checkbox" id="auto" checked> Auto-advance to next after all three answered</label>
  <button id="btncat" title="There is an exported CSV text box in the footer, which can be copied directly">Jump to export</button>
 </div>
</header>

<details id="rub">
 <summary>Judging guidelines (open once and read, about 30 seconds to finish)</summary>
 <p><b>Three-step skim (30–40 seconds per item):</b> 1 First read the title + the first two sentences of the abstract, and remember "what this paper does"; 2 Scan the method names/task names/dataset names/numbers in the review to see whether it is the same thing; 3 Only read the whole review when unsure. Both the abstract and the review can be scrolled; no need to read them fully.</p>
 <table class="rub">
  <tr><th>Dimension</th><th>Values (shortcut keys in parentheses)</th><th>How to judge</th></tr>
  <tr><td>content_consistency<br><small>Most important</small></td>
      <td>consistent(1) / partial(2) / inconsistent(3) / cannot_tell(4)</td>
      <td><b>1</b> The review is talking about this paper (whether finding faults or praising), and the details match.<br>
          <b>2</b> The main body matches, but there is an obvious paragraph talking about another method/task/data, or details contradict the abstract.<br>
          <b>3</b> Most of the content is unrelated to this paper.<br>
          <b>4</b> The abstract is too short and too generic to judge (<i>do not choose this just because "the review is short"</i>).</td></tr>
  <tr><td>quality</td>
      <td>specific(Q) / generic(W) / summary_only(E) / off_topic(R) / author_response(T)</td>
      <td><b>Q</b> Has specific evidence (numbers, tables, formulas, comparisons, specific flaws + reasons).<br>
          <b>W</b> Relevant but vague ("well written / interesting" without specific content).<br>
          <b>E</b> Basically only restates the abstract.<br>
          <b>R</b> Basically unrelated to this paper.<br>
          <b>T</b> Looks like an author response ("We thank the reviewer...", "We will add...").<br>
          <i>Boundary rule: choose Q if there is any specific evidence; when W and E are hard to distinguish, look at "whether it is restating the abstract".</i></td></tr>
  <tr><td>human_like<br><small>Least important, default Z</small></td>
      <td>yes(Z) / unsure(X) / no(C)</td>
      <td>Default <b>Z</b>. Use <b>C</b> only when you see obvious template/machine traces ("As an AI", mechanical numbered stacking, the same sentence pattern repeated).<br>
          <i>Do not judge this item by "whether the content is correct".</i></td></tr>
 </table>
 <p class="hint">Time budget: 45 items × about 40 seconds ≈ 30 minutes. If an item still cannot be decided after 60 seconds, choose 4 / W / X and go directly to the next one; do not get stuck.
 Among the three items, content_consistency and quality are the main items for the agreement rate; the human_like of real reviews is almost constant (the model gives 400/400 yes), so do not spend time on it.</p>
</details>

<div class="grid">
 <div class="card">
  <div class="meta" id="pmeta"></div>
  <h2 id="ptitle"></h2>
  <h2 style="font-size:13px;color:#6a737d;margin:8px 0 4px">Abstract</h2>
  <div class="pane" id="pabs"></div>
 </div>
 <div class="card">
  <div class="meta">Review to judge (<span id="rlen"></span>)</div>
  <div class="pane" id="prev"></div>
 </div>
</div>

<div class="grid" style="grid-template-columns:1fr">
 <div class="card">
  <div class="q" data-field="content_consistency">
   <div class="lab">1 Content consistency <small>content_consistency</small></div>
   <div class="opts"></div>
  </div>
  <div class="q" data-field="quality">
   <div class="lab">2 Quality tier <small>quality</small></div>
   <div class="opts"></div>
  </div>
  <div class="q" data-field="human_like">
   <div class="lab">3 Human-like or not <small>human_like</small></div>
   <div class="opts"></div>
  </div>
  <div class="q">
   <div class="lab">Note <small>Optional (optional, used to record "why")</small></div>
   <textarea id="note" placeholder="For example: the second paragraph talks about another dataset"></textarea>
  </div>
  <div class="row">
   <button id="prevb">← Previous</button>
   <button id="nextb" class="primary">Next →</button>
   <button id="clr">Clear this item</button>
   <span class="hint" id="saved"></span>
  </div>
 </div>
</div>

<details open>
 <summary>Export (after judging the last item, click "Copy" or "Download" and send me the CSV; you can also export at any time in the middle)</summary>
 <div class="row">
  <button id="dl" class="primary">Download CSV</button>
  <button id="copy">Copy CSV</button>
  <span class="hint" id="copyhint"></span>
 </div>
 <textarea id="csvout" spellcheck="false"></textarea>
</details>

<script>
const DATA = __DATA__;
const FIELDS = {
  content_consistency: [["consistent","1"],["partial","2"],["inconsistent","3"],["cannot_tell","4"]],
  quality: [["specific","Q"],["generic","W"],["summary_only","E"],["off_topic","R"],["author_response","T"]],
  human_like: [["yes","Z"],["unsure","X"],["no","C"]]
};
const KEYMAP = {};
for (const f in FIELDS) FIELDS[f].forEach(([v,k]) => KEYMAP[k.toLowerCase()] = [f,v]);
const STORE = "spotcheck_v2_answers";
let ans = JSON.parse(localStorage.getItem(STORE) || "{}");
let idx = 0;

function render() {
  const it = DATA[idx];
  document.getElementById("pos").textContent = it.label + " / " + DATA.length;
  document.getElementById("pmeta").textContent = "Paper " + it.paper_id + " · Row number " + it.row_id + " · Label " + it.label;
  document.getElementById("ptitle").textContent = it.title || "(No title)";
  document.getElementById("pabs").textContent = it.abstract || "(No abstract)";
  document.getElementById("prev").textContent = it.review || "";
  document.getElementById("rlen").textContent = (it.review || "").split(/\s+/).filter(Boolean).length + " words / " + (it.review||"").length + " characters";
  const a = ans[it.uid] || {};
  document.getElementById("note").value = a.note || "";
  document.querySelectorAll(".q[data-field]").forEach(q => {
    const f = q.dataset.field, box = q.querySelector(".opts");
    box.innerHTML = "";
    FIELDS[f].forEach(([v,k]) => {
      const d = document.createElement("div");
      d.className = "opt" + (a[f] === v ? " sel" : "");
      d.innerHTML = "<kbd>" + k + "</kbd>" + v;
      d.onclick = () => set(f, v);
      box.appendChild(d);
    });
  });
  const done = Object.values(ans).filter(x => x.content_consistency && x.quality && x.human_like).length;
  document.getElementById("cnt").textContent = "Completed " + done;
  document.getElementById("pbar").style.width = (100*done/DATA.length) + "%";
  document.getElementById("prevb").disabled = idx === 0;
  document.getElementById("nextb").disabled = idx === DATA.length - 1;
  save(); buildCSV();
}

function save() { localStorage.setItem(STORE, JSON.stringify(ans)); }

function set(f, v) {
  const it = DATA[idx];
  ans[it.uid] = ans[it.uid] || {};
  ans[it.uid][f] = (ans[it.uid][f] === v) ? undefined : v;
  render();
  const a = ans[it.uid];
  if (document.getElementById("auto").checked && a.content_consistency && a.quality && a.human_like && idx < DATA.length-1) {
    setTimeout(() => { idx++; render(); }, 220);
  }
}

function go(d) { idx = Math.max(0, Math.min(DATA.length-1, idx + d)); render(); }

function buildCSV() {
  const head = ["label","uid","row_id","paper_id","human_content_consistency","human_quality","human_human_like","note"];
  const esc = s => '"' + String(s == null ? "" : s).replace(/"/g,'""') + '"';
  const lines = [head.join(",")];
  DATA.forEach(it => {
    const a = ans[it.uid] || {};
    lines.push([it.label, it.uid, it.row_id, it.paper_id, a.content_consistency||"", a.quality||"", a.human_like||"", a.note||""].map(esc).join(","));
  });
  const csv = lines.join("\r\n");
  document.getElementById("csvout").value = csv;
  return csv;
}

document.getElementById("nextb").onclick = () => go(1);
document.getElementById("prevb").onclick = () => go(-1);
document.getElementById("clr").onclick = () => { delete ans[DATA[idx].uid]; render(); };
document.getElementById("note").oninput = e => { const it = DATA[idx]; ans[it.uid] = ans[it.uid] || {}; ans[it.uid].note = e.target.value; save(); buildCSV(); };
document.getElementById("btncat").onclick = () => document.getElementById("csvout").scrollIntoView();
document.getElementById("dl").onclick = () => {
  const blob = new Blob(["\ufeff" + buildCSV()], {type:"text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "audit_spotcheck_filled.csv"; a.click();
};
document.getElementById("copy").onclick = async () => {
  try { await navigator.clipboard.writeText(buildCSV()); document.getElementById("copyhint").textContent = "Copied to clipboard"; }
  catch (e) { document.getElementById("copyhint").textContent = "Copy failed: please manually select all and copy the text box below"; }
};
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "arrowright" || k === "enter") { go(1); e.preventDefault(); return; }
  if (k === "arrowleft") { go(-1); e.preventDefault(); return; }
  if (k === "n") { document.getElementById("note").focus(); e.preventDefault(); return; }
  if (KEYMAP[k]) { set(KEYMAP[k][0], KEYMAP[k][1]); e.preventDefault(); }
});
render();
</script></body></html>
"""


if __name__ == "__main__":
    main()
