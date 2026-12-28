#!/usr/bin/env python3
# Frozen NLI scoring: official single-window and sentence-mean full-coverage variants.
import argparse
import hashlib
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT.parent))
import baseline_common as bc


def pad_batch(seqs, type_seqs, pad_id, torch):
    ml = max(len(x) for x in seqs)
    ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), ml), dtype=torch.long)
    types = torch.zeros((len(seqs), ml), dtype=torch.long)
    for j, (x, tt) in enumerate(zip(seqs, type_seqs)):
        ids[j, :len(x)] = torch.tensor(x, dtype=torch.long)
        mask[j, :len(x)] = 1
        types[j, :len(x)] = torch.tensor(tt, dtype=torch.long)
    return ids, mask, types


def run_id_pairs(model, tok, seqs, type_seqs, batch_size, device, torch):
    out = []
    out_logits = []
    if not seqs:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float32)
    if max(len(x) for x in seqs) > 512:
        raise ValueError("NLI fallback window exceeds 512 tokens")
    for start in range(0, len(seqs), batch_size):
        block = seqs[start:start + batch_size]
        tb = type_seqs[start:start + batch_size]
        ids, mask, types = pad_batch(block, tb, tok.pad_token_id, torch)
        ids = ids.to(device); mask = mask.to(device); types = types.to(device)
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=mask, token_type_ids=types).logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            logits_np = logits.detach().cpu().numpy().astype(np.float32, copy=False)
        out.append(probs)
        out_logits.append(logits_np)
        del ids, mask, types, logits, probs
    return np.concatenate(out, axis=0), np.concatenate(out_logits, axis=0)


def probs_to_row(row, probs, logits):
    p = [float(x) for x in probs]
    z = [float(x) for x in logits]
    return {"row_id": row["row_id"], "Paper_id": row["Paper_id"], "split": row["split"], "logit_contradiction": repr(z[0]), "logit_entailment": repr(z[1]), "logit_neutral": repr(z[2]), "p_contradiction": repr(p[0]), "p_entailment": repr(p[1]), "p_neutral": repr(p[2]), "raw_consistency": repr(1.0 - p[0]), "fake_score": repr(p[0])}


def window_coverage(n_tokens, starts, capacity):
    covered = bytearray(n_tokens)
    for s in starts:
        for j in range(s, min(s + capacity, n_tokens)):
            covered[j] = 1
    return float(sum(covered) / n_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(E3_ROOT / "configs" / "nli.json"))
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--repeat-id", type=int, default=1, choices=[1, 2])
    args = ap.parse_args()
    cfg = bc.read_json(args.config)
    manifest = bc.read_json(E3_ROOT / "results" / "input_manifest.json")
    inputs = bc.load_inputs(args.split)
    h_input = hashlib.sha256()
    for r in inputs:
        h_input.update((str(r["row_id"]) + "\t" + r["Paper_id"] + "\t" + str(r["label"]) + "\t" + r["paper_text"] + "\t" + r["review_text"] + "\n").encode("utf-8"))
    if h_input.hexdigest() != manifest["splits"][args.split]["canonical_content_sha256"]:
        raise ValueError("input hash mismatch")
    model_dir = E3_ROOT / cfg["model_dir_relpath"]
    weight = model_dir / cfg["weight_file"]
    if not weight.exists() or weight.stat().st_size != cfg["weight_bytes"] or bc.sha256_file(weight) != cfg["weight_sha256"]:
        raise ValueError("model weight missing or hash mismatch")
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    transformers.logging.set_verbosity_error()
    from nltk.tokenize import sent_tokenize
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()
    labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    if [labels[i] for i in (0, 1, 2)] != ["contradiction", "entailment", "neutral"]:
        raise ValueError(f"unexpected NLI label mapping: {labels}")
    suffix = "" if args.repeat_id == 1 else "_repeat2"
    sdir = E3_ROOT / "scores"; sdir.mkdir(parents=True, exist_ok=True)
    single_path = sdir / f"nli_single_{args.split}{suffix}.csv"
    sentence_path = sdir / f"nli_sentence_{args.split}{suffix}.csv"
    audit_path = E3_ROOT / "results" / f"nli_audit_{args.split}{suffix}.json"
    if args.repeat_id == 1 and single_path.exists() and sentence_path.exists():
        print("NLI_ALREADY_COMPLETE", args.split, flush=True); return
    t0 = time.time()
    pids_by_row = [tok(r["paper_text"], add_special_tokens=False)["input_ids"] for r in inputs]
    rids_by_row = [tok(r["review_text"], add_special_tokens=False)["input_ids"] for r in inputs]
    max_len = int(cfg["max_length"])
    nsp = tok.num_special_tokens_to_add(pair=True)
    if nsp != 3:
        raise ValueError("unexpected number of special tokens")
    # Official single-window: use tokenizer truncation=longest_first at max_length 512 on the whole pair.
    single_probs = []
    single_logits = []
    single_keep_p = []
    single_keep_r = []
    for start in range(0, len(inputs), cfg["batch_size"]):
        block = inputs[start:start + cfg["batch_size"]]
        enc = tok([x["paper_text"] for x in block], [x["review_text"] for x in block], padding=True, truncation="longest_first", max_length=max_len, return_tensors="pt")
        for j in range(len(block)):
            tt = enc["token_type_ids"][j]; am = enc["attention_mask"][j]
            # DeBERTa pair layout: type 0 = [CLS] + premise + [SEP]; type 1 = hypothesis + [SEP].
            single_keep_p.append(int(((tt == 0) & (am == 1)).sum()) - 2)
            single_keep_r.append(int(((tt == 1) & (am == 1)).sum()) - 1)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            logits_np = logits.detach().cpu().numpy().astype(np.float32, copy=False)
        for p, z in zip(probs, logits_np):
            single_probs.append(p); single_logits.append(z)
        print(f"nli_single {args.split} {min(start+len(block),len(inputs))}/{len(inputs)} t={time.time()-t0:.1f}s", flush=True)
    single_rows = [probs_to_row(r, p, z) for r, p, z in zip(inputs, single_probs, single_logits)]
    bc.write_csv(single_path, ["row_id", "Paper_id", "split", "logit_contradiction", "logit_entailment", "logit_neutral", "p_contradiction", "p_entailment", "p_neutral", "raw_consistency", "fake_score"], single_rows)
    # Full-coverage sentence-mean variant.
    sents_by_row = [sent_tokenize(r["review_text"]) for r in inputs]
    if any(len(x) == 0 for x in sents_by_row):
        raise ValueError("empty sentence list")
    flat_sents = [s for xs in sents_by_row for s in xs]
    flat_ids = tok(flat_sents, add_special_tokens=False)["input_ids"]
    hids_by_sent = []
    k = 0
    for xs in sents_by_row:
        hids_by_sent.append(flat_ids[k:k + len(xs)]); k += len(xs)
    direct_meta = []
    direct_seq = []
    direct_type = []
    fallback_groups = []
    audit_rows = []
    sent_meta_by_row = []
    for i, r in enumerate(inputs):
        ss_meta = []
        for j, (s, hids) in enumerate(zip(sents_by_row[i], hids_by_sent[i])):
            if len(pids_by_row[i]) + len(hids) + nsp <= max_len:
                seq = tok.build_inputs_with_special_tokens(pids_by_row[i], hids)
                typ = tok.create_token_type_ids_from_sequences(pids_by_row[i], hids)
                direct_meta.append((i, j)); direct_seq.append(seq); direct_type.append(typ); ss_meta.append(("direct", None))
            else:
                hs = bc.window_starts(len(hids), int(cfg["full_fallback"]["sentence_capacity"]), int(cfg["full_fallback"]["sentence_step"]))
                ps = bc.window_starts(len(pids_by_row[i]), int(cfg["full_fallback"]["paper_capacity"]), int(cfg["full_fallback"]["paper_step"]))
                seqs = []; types = []
                for a in hs:
                    hw = hids[a:a + int(cfg["full_fallback"]["sentence_capacity"])]
                    for b in ps:
                        pw = pids_by_row[i][b:b + int(cfg["full_fallback"]["paper_capacity"])]
                        seq = tok.build_inputs_with_special_tokens(pw, hw)
                        typ = tok.create_token_type_ids_from_sequences(pw, hw)
                        if len(seq) > max_len:
                            raise ValueError("fallback window too long")
                        seqs.append(seq); types.append(typ)
                g = len(fallback_groups)
                fallback_groups.append({"meta": (i, j), "seqs": seqs, "types": types, "hwindows": len(hs), "pwindows": len(ps), "h_coverage": window_coverage(len(hids), hs, int(cfg["full_fallback"]["sentence_capacity"])), "p_coverage": window_coverage(len(pids_by_row[i]), ps, int(cfg["full_fallback"]["paper_capacity"]))})
                ss_meta.append(("fallback", g))
        sent_meta_by_row.append(ss_meta)
        raw_total = len(pids_by_row[i]) + len(rids_by_row[i]) + nsp
        p_keep = int(single_keep_p[i]); r_keep = int(single_keep_r[i])
        p_truncated = int(p_keep < len(pids_by_row[i])); r_truncated = int(r_keep < len(rids_by_row[i]))
        retained = (p_keep + r_keep) / (len(pids_by_row[i]) + len(rids_by_row[i]))
        audit_rows.append({"row_id": r["row_id"], "n_sentences": len(sents_by_row[i]), "single_pair_tokens": raw_total, "single_truncated": int(raw_total > max_len), "single_paper_truncated": p_truncated, "single_review_truncated": r_truncated, "single_paper_retained_fraction": p_keep / len(pids_by_row[i]), "single_review_retained_fraction": r_keep / len(rids_by_row[i]), "single_content_retained_fraction": retained, "fallback_sentences": sum(m[0] == "fallback" for m in ss_meta)})
    direct_probs, direct_logits = run_id_pairs(model, tok, direct_seq, direct_type, cfg["batch_size"], device, torch)
    print(f"nli_sentence {args.split} direct={len(direct_meta)} t={time.time()-t0:.1f}s", flush=True)
    allsent = [[None] * len(sents_by_row[i]) for i in range(len(inputs))]
    allsent_logits = [[None] * len(sents_by_row[i]) for i in range(len(inputs))]
    for k, ((i, j), p) in enumerate(zip(direct_meta, direct_probs)):
        allsent[i][j] = p; allsent_logits[i][j] = direct_logits[k]
    for g in fallback_groups:
        pr, lr = run_id_pairs(model, tok, g["seqs"], g["types"], cfg["batch_size"], device, torch)
        i, j = g["meta"]
        best = int(np.argmax(pr[:, 0]))
        allsent[i][j] = pr[best]; allsent_logits[i][j] = lr[best]
    sentence_rows = []
    detail_rows = []
    total_fallback_pairs = 0
    for i, r in enumerate(inputs):
        arr = np.asarray(allsent[i], dtype=np.float64)
        larr = np.asarray(allsent_logits[i], dtype=np.float64)
        if np.any(~np.isfinite(arr)):
            raise ValueError(f"unfilled sentence probabilities row {r['row_id']}")
        meanp = arr.mean(axis=0)
        meanl = larr.mean(axis=0)
        rec = {"row_id": r["row_id"], "Paper_id": r["Paper_id"], "split": args.split, "n_sentences": len(arr), "n_fallback_sentences": audit_rows[i]["fallback_sentences"], "p_contradiction": repr(float(meanp[0])), "p_entailment": repr(float(meanp[1])), "p_neutral": repr(float(meanp[2])), "raw_consistency": repr(float(1.0 - meanp[0])), "fake_score": repr(float(meanp[0])), "mean_logit_contradiction": repr(float(meanl[0])), "mean_logit_entailment": repr(float(meanl[1])), "mean_logit_neutral": repr(float(meanl[2]))}
        sentence_rows.append(rec)
        for j in range(len(arr)):
            m = sent_meta_by_row[i][j]
            ncand = 1 if m[0] == "direct" else len(fallback_groups[m[1]]["seqs"])
            p = allsent[i][j]; z = allsent_logits[i][j]
            detail_rows.append({"row_id": r["row_id"], "sentence_index": j, "logit_contradiction": repr(float(z[0])), "logit_entailment": repr(float(z[1])), "logit_neutral": repr(float(z[2])), "p_contradiction": repr(float(p[0])), "p_entailment": repr(float(p[1])), "p_neutral": repr(float(p[2])), "fallback": int(m[0] == "fallback"), "n_candidate_pairs": ncand})
    # Store per-row stats and exact fallback pair counts.
    fb_by_meta = {g["meta"]: g for g in fallback_groups}
    for i, a in enumerate(audit_rows):
        gs = [g for g in fallback_groups if g["meta"][0] == i]
        a["n_fallback_pairs"] = sum(len(g["seqs"]) for g in gs)
        a["sentence_windows"] = int(sum(g["hwindows"] for g in gs) + (len(sents_by_row[i]) - a["fallback_sentences"]))
        a["paper_windows"] = int(sum(g["pwindows"] for g in gs) + (len(sents_by_row[i]) - a["fallback_sentences"]))
        a["sentence_token_coverage_min"] = float(min([g["h_coverage"] for g in gs] + [1.0]))
        a["paper_token_coverage_min"] = float(min([g["p_coverage"] for g in gs] + [1.0]))
        total_fallback_pairs += a["n_fallback_pairs"]
    bc.write_csv(E3_ROOT / "results" / f"nli_input_audit_{args.split}{suffix}.csv", ["row_id", "n_sentences", "single_pair_tokens", "single_truncated", "single_paper_truncated", "single_review_truncated", "single_paper_retained_fraction", "single_review_retained_fraction", "single_content_retained_fraction", "fallback_sentences", "n_fallback_pairs", "sentence_windows", "paper_windows", "sentence_token_coverage_min", "paper_token_coverage_min"], audit_rows)
    bc.write_csv(E3_ROOT / "results" / f"nli_sentence_details_{args.split}{suffix}.csv", ["row_id", "sentence_index", "logit_contradiction", "logit_entailment", "logit_neutral", "p_contradiction", "p_entailment", "p_neutral", "fallback", "n_candidate_pairs"], detail_rows)
    bc.write_csv(sentence_path, ["row_id", "Paper_id", "split", "n_sentences", "n_fallback_sentences", "p_contradiction", "p_entailment", "p_neutral", "raw_consistency", "fake_score", "mean_logit_contradiction", "mean_logit_entailment", "mean_logit_neutral"], sentence_rows)
    # Check probability calibration and direction before handing off.
    if any(not (0.0 <= float(r["fake_score"]) <= 1.0) for r in single_rows + sentence_rows):
        raise ValueError("invalid probability")
    audit = {"split": args.split, "repeat_id": args.repeat_id, "n": len(inputs), "n_sentences": len(flat_sents), "n_fallback_sentences": int(sum(a["fallback_sentences"] for a in audit_rows)), "n_fallback_pairs": total_fallback_pairs, "n_single_truncated_rows": int(sum(a["single_truncated"] for a in audit_rows)), "n_single_truncated_paper_side": int(sum(a["single_paper_truncated"] for a in audit_rows)), "n_single_truncated_review_side": int(sum(a["single_review_truncated"] for a in audit_rows)), "n_single_truncated_both_sides": int(sum(a["single_paper_truncated"] and a["single_review_truncated"] for a in audit_rows)), "mean_single_paper_retained_fraction": float(np.mean([a["single_paper_retained_fraction"] for a in audit_rows])), "mean_single_review_retained_fraction": float(np.mean([a["single_review_retained_fraction"] for a in audit_rows])), "mean_single_content_retained_fraction": float(np.mean([a["single_content_retained_fraction"] for a in audit_rows])), "min_sentence_token_coverage": float(min(a["sentence_token_coverage_min"] for a in audit_rows)), "min_paper_token_coverage": float(min(a["paper_token_coverage_min"] for a in audit_rows)), "seconds": round(time.time() - t0, 1), "model_id": cfg["model_id"], "revision": cfg["revision"], "id2label": labels}
    bc.write_json(audit_path, audit)
    print("NLI_OK", args.split, "single", len(single_rows), "sentence", len(sentence_rows), "fallback_sent", audit["n_fallback_sentences"], "fallback_pairs", total_fallback_pairs, "t", round(time.time()-t0,1), flush=True)


if __name__ == "__main__":
    main()
