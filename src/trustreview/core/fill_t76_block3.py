# Fill the T7.6 block 3 (attention aggregation) results into section 7.3 of "experiment_results.md".
# Data source: blocks.t76_attn in Full Experiments/results/t76_result.json.
# Usage: run from the repository root: D:\Python\python.exe "Full Experiments\code\fill_t76_block3.py"
import io
import json
import os

R = os.path.join("Full Experiments", "results")
DOC = os.path.join('Initial submission', 'Full improvement experiment', 'experiment_results.md')

with io.open(os.path.join(R, "t76_result.json"), encoding="utf-8") as fh:
    d = json.load(fh)
b = d["blocks"].get("t76_attn")
if not b:
    raise SystemExit('t76_result.json has no t76_attn (block three not finished yet?)')

def fm(v):
    # Negative numbers use the full-width minus sign U+2212 throughout the document (ASCII hyphen looks like a dash in Chinese text)
    return ("%+.4f" % v).replace("-", "\u2212")


rows = []
for x in b["per_seed"]:
    # Do not write run directory numbers: this document is for the project team, and she cannot read directory numbers (internal IDs never go into external documents)
    rows.append("| seed %d | %.4f | %.4f | %s |"
                % (x["seed"], x["auroc_base"], x["auroc_var"], fm(x["delta"])))
delta = b["delta_mean"]
lo, hi = b["ci95_by_paper"]
verdict = b["verdict_vs_equiv"]

NEW = """### 7.3 Attention aggregation

Change the aggregation method for meta-paths from mean pooling to attention pooling (`--context_encoder attention`), 3 seeds, paired with the baseline on the same seed:

| seed | Mean pooling (baseline) | Attention pooling | Δ |
|---|---|---|---|
%s

After switching aggregation to attention, the paired AUROC difference is **%s**, interval **[%s, %s]**, judged "%s".

""" % ("\n".join(rows), fm(delta), fm(lo), fm(hi), verdict)

t = io.open(DOC, encoding="utf-8").read()
i = t.find("""### 7.3 Attention aggregation
""")
assert i >= 0, 'No section 7.3 heading found'
# The anchor must be the next level-2 heading, not "---": the markdown table separator row `|---|---|`
# also contains "---", so using it as an anchor cuts off the next section's heading and table header together (hit once).
j = t.find("\n## ", i + 1)
assert j > i, 'No second-level heading after 7.3 found'
t = t[:i] + NEW + t[j + 1:]
io.open(DOC, "w", encoding="utf-8", newline="\n").write(t)
print('Wrote block three results into 7.3: Δ%+.4f [%+.4f, %+.4f] %s' % (delta, lo, hi, verdict))
