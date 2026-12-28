# 生成人工抽检用的填表页面（HTML，单文件、离线可用、键盘优先）与空白模板。
# 目的：把 45 条盲表从"Excel 里读长文本 + 下拉框"改成"左右分栏阅读 + 一键判定 + 自动跳下一条"。
# 同时修掉原表的两个问题：① 去掉 `arm` 列（它泄露了哪 10 条是注意力检查的拼假）；
# ② 行序打乱、标签重编为 S01…，真实 uid 仍保留在表里供 --task spotcheck-merge 配对。
# 用法（本机，工作目录 /workspace/trustreview）：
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
    ap.add_argument("--key", default="", help="uid → arm 的对照表，放 .tools 里不入库，保持盲态")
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
    print("写出填表页面 %s（%d 条）" % (os.path.abspath(args.out_html), len(items)))
    print("写出空白模板 %s" % os.path.abspath(args.out_csv))
    if args.key:
        print("写出盲态对照表 %s（不入库，仅用于事后分层统计）" % os.path.abspath(args.key))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>审稿盲表抽检（__N__ 条）</title>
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
  <span class="pill" id="cnt">已完成 0</span>
  <span class="prog"><i id="pbar"></i></span>
  <span class="hint">1-4 一致性 · Q W E R T 质量 · Z X C 像不像人写 · ←/→ 翻页 · Enter 下一条 · N 备注</span>
  <label class="hint"><input type="checkbox" id="auto" checked> 三项答完自动下一条</label>
  <button id="btncat" title="页脚有导出的 CSV 文本框，可直接复制">跳到导出</button>
 </div>
</header>

<details id="rub">
 <summary>判定规范（点开看一次就够，约 30 秒读完）</summary>
 <p><b>三步略读（每条 30–40 秒）：</b>① 先读标题 + 摘要前两句，记住"这篇论文做什么"；② 扫评审里的方法名/任务名/数据集名/数字，看是不是同一件事；③ 只有拿不准时才通读评审。摘要与评审都可滚动，不用读完。</p>
 <table class="rub">
  <tr><th>维度</th><th>取值（括号里是快捷键）</th><th>判法</th></tr>
  <tr><td>content_consistency<br><small>最重要</small></td>
      <td>consistent(1) / partial(2) / inconsistent(3) / cannot_tell(4)</td>
      <td><b>1</b> 评审谈的就是这篇论文（挑毛病或夸都算），细节能对上。<br>
          <b>2</b> 主体对得上，但有明显一段在讲别的方法/任务/数据，或细节与摘要矛盾。<br>
          <b>3</b> 大半内容与这篇论文无关。<br>
          <b>4</b> 摘要太短太泛、无法判断（<i>不要因为"评审短"就选它</i>）。</td></tr>
  <tr><td>quality</td>
      <td>specific(Q) / generic(W) / summary_only(E) / off_topic(R) / author_response(T)</td>
      <td><b>Q</b> 有具体依据（数字、表格、公式、对比、具体缺陷+理由）。<br>
          <b>W</b> 相关但空泛（"well written / interesting" 而无具体内容）。<br>
          <b>E</b> 基本只复述摘要。<br>
          <b>R</b> 与本文基本无关。<br>
          <b>T</b> 像作者回复（"We thank the reviewer…"、"We will add…"）。<br>
          <i>边界规则：有任一具体依据就选 Q；W 与 E 难分时看"是不是在复述摘要"。</i></td></tr>
  <tr><td>human_like<br><small>最次要，默认 Z</small></td>
      <td>yes(Z) / unsure(X) / no(C)</td>
      <td>默认 <b>Z</b>。<b>C</b> 只在看到明显模板/机器痕迹时用（"As an AI"、机械编号堆砌、同一句式反复）。<br>
          <i>不要用"内容对不对"判断这一项。</i></td></tr>
 </table>
 <p class="hint">时间预算：45 条 × 约 40 秒 ≈ 30 分钟。某条 60 秒还定不下来就选 4 / W / X 直接下一条，别纠缠。
 三项里 content_consistency 与 quality 是一致率的主项；真评审的 human_like 几乎是常数（模型给的是 400/400 yes），别在它上面花时间。</p>
</details>

<div class="grid">
 <div class="card">
  <div class="meta" id="pmeta"></div>
  <h2 id="ptitle"></h2>
  <h2 style="font-size:13px;color:#6a737d;margin:8px 0 4px">摘要</h2>
  <div class="pane" id="pabs"></div>
 </div>
 <div class="card">
  <div class="meta">待判评审（<span id="rlen"></span>）</div>
  <div class="pane" id="prev"></div>
 </div>
</div>

<div class="grid" style="grid-template-columns:1fr">
 <div class="card">
  <div class="q" data-field="content_consistency">
   <div class="lab">① 内容一致性 <small>content_consistency</small></div>
   <div class="opts"></div>
  </div>
  <div class="q" data-field="quality">
   <div class="lab">② 质量档 <small>quality</small></div>
   <div class="opts"></div>
  </div>
  <div class="q" data-field="human_like">
   <div class="lab">③ 像不像人写 <small>human_like</small></div>
   <div class="opts"></div>
  </div>
  <div class="q">
   <div class="lab">备注 <small>选填（可选，用于记下"为什么"）</small></div>
   <textarea id="note" placeholder="例如：第二段讲的是另一个数据集"></textarea>
  </div>
  <div class="row">
   <button id="prevb">← 上一条</button>
   <button id="nextb" class="primary">下一条 →</button>
   <button id="clr">清空本条</button>
   <span class="hint" id="saved"></span>
  </div>
 </div>
</div>

<details open>
 <summary>导出（判完最后一条后点"复制"或"下载"，把 CSV 发我即可；中途也可以随时导出）</summary>
 <div class="row">
  <button id="dl" class="primary">下载 CSV</button>
  <button id="copy">复制 CSV</button>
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
  document.getElementById("pmeta").textContent = "论文 " + it.paper_id + " · 行号 " + it.row_id + " · 标签 " + it.label;
  document.getElementById("ptitle").textContent = it.title || "(无标题)";
  document.getElementById("pabs").textContent = it.abstract || "(无摘要)";
  document.getElementById("prev").textContent = it.review || "";
  document.getElementById("rlen").textContent = (it.review || "").split(/\s+/).filter(Boolean).length + " 词 / " + (it.review||"").length + " 字符";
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
  document.getElementById("cnt").textContent = "已完成 " + done;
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
  try { await navigator.clipboard.writeText(buildCSV()); document.getElementById("copyhint").textContent = "已复制到剪贴板"; }
  catch (e) { document.getElementById("copyhint").textContent = "复制失败：请手动全选下面的文本框复制"; }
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
