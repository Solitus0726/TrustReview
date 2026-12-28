# T7.2 case adjudication form generation: turn the §9 qualitative cases into a blinded form in random order with no labels or scores.
# Interpretation asks only one thing: is the "indicated location" in the file correct (correct / incorrect / unclear).
# Usage: run from the repository root: D:\Python\python.exe "Full Experiments\code\make_t72_form.py"

import html
import json
import os
import random

R = os.path.join("Full Experiments", "results")
with open(os.path.join(R, "t72_tables.json"), encoding="utf-8") as fh:
    data = json.load(fh)

cases = data["cases"]
random.Random(20260923).shuffle(cases)  # Fixed seed, only shuffle the order, no information leakage

rows = []
for i, c in enumerate(cases, 1):
    rows.append("""
  <div class="case">
    <h3>Case %d</h3>
    <p class="q"><b>Claim under review:</b>%s</p>
    <p class="q"><b>Fact on the paper side:</b>%s</p>
    <p class="q"><b>Indicated location:</b>%s</p>
    <p class="ask">Is this "location" correct?
      <label><input type="radio" name="c%d" value="correct"> Correct</label>
      <label><input type="radio" name="c%d" value="incorrect"> Incorrect</label>
      <label><input type="radio" name="c%d" value="unclear"> Unclear</label>
    </p>
    <p class="note">Note: <input type="text" name="n%d" size="60"></p>
  </div>""" % (i, html.escape(c["claim"]), html.escape(c["paper_side"]),
               html.escape(c["loc"]),
               i - 1, i - 1, i - 1, i - 1))

doc = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>T7.2 Case Judgment Table</title>
<style>
 body{font-family:"Microsoft YaHei",sans-serif;max-width:900px;margin:24px auto;line-height:1.6}
 .case{border:1px solid #ccc;border-radius:6px;padding:12px 16px;margin:16px 0}
 .q{margin:6px 0}.ask{margin:12px 0 6px;font-weight:700}
 .note{color:#555;font-size:90%}
 .hdr{background:#f6f6f6;border-left:4px solid #888;padding:10px 14px}
 button{margin-top:16px;padding:8px 22px;font-size:16px}
 textarea{width:100%;height:70px}
</style></head><body>
<h1>T7.2 Qualitative Case Judgment Table</h1>
<div class="hdr">
<p>There is only one judgment question: <b>whether the "indicated location" is pointed out correctly</b>. Please <b>do not</b> consult the source files; just judge by intuition.</p>
<p>This table <b>does not show</b> whether the cases are real or fake, their sources, or the model scores; the case order is fixed but differs from the original file.</p>
<p>After judging, click the button below and paste the generated text back to the assistant in full.</p>
</div>
__ROWS__
<button onclick="dump()">Generate Judgment Results</button>
<textarea id="out" placeholder="After clicking the button above, the result text will appear here; copy it in full and paste it back."></textarea>
<script>
function dump(){
  var v={};
  document.querySelectorAll('input[type=radio]:checked').forEach(function(e){v[e.name]=e.value;});
  var lines=[];
  for(var i=0;i<__N__;i++){
    var n=document.querySelector('input[name=n'+i+']');
    lines.push('case'+(i+1)+'\t'+(v['c'+i]||'Not judged')+'\t'+(n&&n.value?n.value:''));
  }
  document.getElementById('out').value=lines.join('\n');
}
</script>
</body></html>
"""
doc = doc.replace("__ROWS__", "".join(rows)).replace("__N__", str(len(cases)))

p = os.path.join(R, 'T7.2-Case interpretation table.html')
with open(p, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(doc)

# Control table not stored in the repository: case number -> row_id (used after annotation to compute hit rate / agreement rate)
key = os.path.join(".tools", "t72_case_key.tsv")
os.makedirs(".tools", exist_ok=True)
with open(key, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("case\trow_id\tverdict_model\tsource\tprob_fake\n")
    for i, c in enumerate(cases, 1):
        fh.write("%d\t%d\t%s\t%s\t%.4f\n" % (i, c["row_id"], c["verdict"],
                                             c["source"], c["prob_fake"]))
print('Write out', p)
print('blind-state comparison table (not stored in database)', key)
