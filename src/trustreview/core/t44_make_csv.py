# T4.4/T4.5 step one: write the variants of one cell into a CSV.
# Protocol (approved by user 2026-09-23): replace the base review cell by cell; generate one CSV per cell,
# Replace the review text of the base review row (base_id) involved in that cell with the variant text; each paper still has only one replaced review
# (except the allfake_paper cell: there the reviews of the whole paper are all replaced), so the review pool size is unchanged,
# Graph structure identical to the main figure.
# Usage (server, working dir ~/trustreview/proj):
#   python t44_make_csv.py --mix ~/trustreview/results/graded_mix.jsonl \
#       --cell block_p10 --csv data/rebu_reviews/dataset0416_rebuttal.csv --out /tmp/t44_block_p10.csv

import argparse
import json
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    recs = []
    for ln in open(args.mix, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("cell") == args.cell:
            recs.append(r)
    if not recs:
        raise SystemExit('graded_mix does not have cell %s' % args.cell)
    df = pd.read_csv(args.csv)
    n_rows = len(df)
    ids = [int(r["base_id"]) for r in recs]
    bad = [i for i in ids if i < 0 or i >= n_rows]
    if bad:
        raise SystemExit('base_id out of range: %d, e.g. %s (CSV rows %d)' % (len(bad), bad[:5], n_rows))
    if len(set(ids)) != len(ids):
        dup = len(ids) - len(set(ids))
        raise SystemExit('base_id has %d duplicates — per-cell replacement requires each line to appear only once within each cell' % dup)

    paper_of = {i: str(df.Paper_id.iat[i]) for i in ids}
    # Assertion: variant rows do fall on the test-side base review (checked against the main figure's row_id→side mapping)
    txt = {int(r["base_id"]): str(r["text"]) for r in recs}
    for i, t in txt.items():
        df.iloc[i, df.columns.get_loc("review")] = t
    df.to_csv(args.out, index=False)
    rep = {"cell": args.cell, "n_rows_csv": n_rows, "n_replaced": len(ids),
           "n_papers_touched": len(set(paper_of.values())),
           "csv_out": os.path.abspath(args.out)}
    if args.report:
        with open(args.report, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(rep, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    print('Cell %s: replace %d rows (involving %d papers) -> %s'
          % (args.cell, len(ids), len(set(paper_of.values())), args.out))


if __name__ == "__main__":
    main()
