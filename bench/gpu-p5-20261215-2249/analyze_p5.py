#!/usr/bin/env python3
"""Compare P5 token IDs per prompt/rep against b12977-none and summarize speeds."""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load(label):
    with open(os.path.join(RES, label, "summary.json")) as f:
        summary = json.load(f)
    toks = {}
    with open(os.path.join(RES, label, "tokens.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if not r.get("warmup"):
                toks[(r["id"], r["rep"])] = r["tokens"]
    runs = []
    with open(os.path.join(RES, label, "runs.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if not r.get("warmup"):
                runs.append(r)
    return summary, toks, runs


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def main():
    ref_summary, ref_toks, _ = load("b12977-none")
    labels = sorted(os.listdir(RES))
    report = {}
    for label in labels:
        summary, toks, runs = load(label)
        per_prompt_match = {}
        diffs = {}
        for pid in ref_summary["per_prompt"]:
            ok = True
            for rep in range(3):
                d = first_diff(ref_toks[(pid, rep)], toks[(pid, rep)])
                if d is not None:
                    ok = False
                    diffs[f"{pid}/rep{rep}"] = d
            per_prompt_match[pid] = ok
        all_match = all(per_prompt_match.values())
        dec_per_rep = [round(statistics.median([r["decode_tps"] for r in runs if r["rep"] == rep]), 2) for rep in range(3)]
        long_dec_per_rep = [round([r["decode_tps"] for r in runs if r["rep"] == rep and r["id"] == "long"][0], 2) for rep in range(3)]
        report[label] = {
            "summary": summary,
            "all_prompts_match_b12977_none": all_match,
            "per_prompt_match": per_prompt_match,
            "first_diff_token_idx": diffs,
            "decode_median_per_rep": dec_per_rep,
            "long_decode_per_rep": long_dec_per_rep,
        }
        print(f"{label:32s} match={str(all_match):5s} decode_all={summary['decode_tps_median_all']:6.2f} "
              f"long_prompt={summary['prompt_tps_median_long']:6.1f} per_rep_dec={dec_per_rep} "
              f"prompts_matched={sum(per_prompt_match.values())}/6")
        if diffs:
            print(f"   first diffs (0-based): {diffs}")
    with open(os.path.join(HERE, "analysis.json"), "x") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
