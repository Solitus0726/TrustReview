# T7.2 案例判读表生成：把 §9 的定性案例做成随机顺序、不含标签与分数的盲判表单。
# 判读只问一件事：文件里「指出的位置」对不对（对 / 不对 / 说不清）。
# 用法：在仓库根目录执行  D:\Python\python.exe "Full Experiments\code\make_t72_form.py"

import html
import json
import os
import random

R = os.path.join("Full Experiments", "results")
with open(os.path.join(R, "t72_tables.json"), encoding="utf-8") as fh:
    data = json.load(fh)

cases = data["cases"]
random.Random(20260923).shuffle(cases)  # 固定种子，只打乱顺序、不泄露信息

rows = []
for i, c in enumerate(cases, 1):
    rows.append("""
  <div class="case">
    <h3>案例 %d</h3>
    <p class="q"><b>评审的论断：</b>%s</p>
    <p class="q"><b>论文侧的事实：</b>%s</p>
    <p class="q"><b>指出的位置：</b>%s</p>
    <p class="ask">这个「位置」指得对不对？
      <label><input type="radio" name="c%d" value="对"> 对</label>
      <label><input type="radio" name="c%d" value="不对"> 不对</label>
      <label><input type="radio" name="c%d" value="说不清"> 说不清</label>
    </p>
    <p class="note">备注：<input type="text" name="n%d" size="60"></p>
  </div>""" % (i, html.escape(c["claim"]), html.escape(c["paper_side"]),
               html.escape(c["loc"]),
               i - 1, i - 1, i - 1, i - 1))

doc = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>T7.2 案例判读表</title>
<style>
 body{font-family:"Microsoft YaHei",sans-serif;max-width:900px;margin:24px auto;line-height:1.6}
 .case{border:1px solid #ccc;border-radius:6px;padding:12px 16px;margin:16px 0}
 .q{margin:6px 0}.ask{margin:12px 0 6px;font-weight:700}
 .note{color:#555;font-size:90%}
 .hdr{background:#f6f6f6;border-left:4px solid #888;padding:10px 14px}
 button{margin-top:16px;padding:8px 22px;font-size:16px}
 textarea{width:100%;height:70px}
</style></head><body>
<h1>T7.2 定性案例判读表</h1>
<div class="hdr">
<p>判读问题只有一个：<b>「指出的位置」指得对不对</b>。请<b>不要</b>查阅来源文件，按直觉判断即可。</p>
<p>本表<b>不显示</b>案例真假、来源与模型分数；案例顺序固定但与原文件不同。</p>
<p>判完后点下方按钮，把生成的文本整段回贴给助手。</p>
</div>
__ROWS__
<button onclick="dump()">生成判读结果</button>
<textarea id="out" placeholder="点上面的按钮后，这里会出现结果文本；把它整段复制回贴。"></textarea>
<script>
function dump(){
  var v={};
  document.querySelectorAll('input[type=radio]:checked').forEach(function(e){v[e.name]=e.value;});
  var lines=[];
  for(var i=0;i<__N__;i++){
    var n=document.querySelector('input[name=n'+i+']');
    lines.push('case'+(i+1)+'\\t'+(v['c'+i]||'未判')+'\\t'+(n&&n.value?n.value:''));
  }
  document.getElementById('out').value=lines.join('\\n');
}
</script>
</body></html>
"""
doc = doc.replace("__ROWS__", "".join(rows)).replace("__N__", str(len(cases)))

p = os.path.join(R, "T7.2-案例判读表.html")
with open(p, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(doc)

# 不入库的对照表：案例号 -> row_id（判读完成后用来算命中率/一致率）
key = os.path.join(".tools", "t72_case_key.tsv")
os.makedirs(".tools", exist_ok=True)
with open(key, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("case\trow_id\tverdict_model\tsource\tprob_fake\n")
    for i, c in enumerate(cases, 1):
        fh.write("%d\t%d\t%s\t%s\t%.4f\n" % (i, c["row_id"], c["verdict"],
                                             c["source"], c["prob_fake"]))
print("写出", p)
print("盲态对照表（不入库）", key)
