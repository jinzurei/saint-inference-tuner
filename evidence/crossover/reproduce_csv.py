#!/usr/bin/env python3
"""Recompute figures/data/crossover.csv from the run records in this bundle (standard library only, read-only, no inference).

  python3 evidence/crossover/reproduce_csv.py            print the comparison, exit 1 on any mismatch
  python3 evidence/crossover/reproduce_csv.py --rows     also list, per CSV row, the input file and the pair ids it was computed from
  python3 evidence/crossover/reproduce_csv.py --write F  also write the recomputed table to F (same columns as the CSV)

It loads the shipped analysis code (tool/xover.py for the Q6_K rows, tool/xover_c.py for the Q4_K_M and Q3_K_S rows) and runs it on
the shipped run records: runs.jsonl (Q6_K, phases F/A/R/B), archive/c-*/runs_c.jsonl and runs_c.jsonl (Q4_K_M and Q3_K_S). The
pairing and bootstrap code is the original, seeded and deterministic, so the numbers must match the CSV exactly as printed there.
Nothing is written inside the bundle."""
import csv
import importlib.util
import json
import os
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the bundle
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["XOVER_ROOT"] = HERE  # the shipped scripts read their inputs relative to this directory
CSV_PATH = os.path.join(HERE, "..", "..", "figures", "data", "crossover.csv")

# (label, path, boot): the same session list and order as tool/merge_c_sessions.py
SESSIONS = (("daytime", "archive/c-daytime-2026-12-07/runs_c.jsonl", "pre"), ("g3", "archive/c-g3-2026-12-07/runs_c.jsonl", "pre"),
            ("g4", "archive/c-g4-2026-12-07/runs_c.jsonl", "post"), ("q3", "runs_c.jsonl", "post"))
Q6_PHASES = ("F", "A", "R", "B")
FIELDS = ("quant", "session", "cgroup_limit_gib", "logged_ratio", "pairs", "d1_decode_pct", "d1_ci_low", "d1_ci_high", "direct_faster_pairs",
          "d2_decode_pct", "d2_ci_low", "d2_ci_high", "prompt_pct", "mmap_d1_tps", "direct_d1_tps")


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "tool", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_jsonl(path):
    with open(os.path.join(HERE, path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def session_label(quant, labels):
    if quant == "Q6_K":
        return "Q6_K overnight (pre-reboot boot)"
    if quant == "Q3_K_S":
        return "S3 post-reboot (same boot as S2)"
    boots = {b for label, _, b in SESSIONS if label in labels}
    return {"pre": "S1 pre-reboot", "post": "S2 post-reboot"}[boots.pop()] if len(boots) == 1 else "mixed"


def row(quant, limit, e, labels):
    f1 = "%.1f"
    return {"quant": quant, "session": session_label(quant, labels), "cgroup_limit_gib": "%g" % limit, "logged_ratio": "%.2f" % e["ratio"],
            "pairs": str(e["n"]), "d1_decode_pct": f1 % e["d1_pct"][0], "d1_ci_low": f1 % e["d1_pct"][1], "d1_ci_high": f1 % e["d1_pct"][2],
            "direct_faster_pairs": str(e["d1_pos"]), "d2_decode_pct": f1 % e["d2_pct"][0], "d2_ci_low": f1 % e["d2_pct"][1],
            "d2_ci_high": f1 % e["d2_pct"][2], "prompt_pct": f1 % e["dp_pct"][0], "mmap_d1_tps": "%.2f" % e["mmap_r1"],
            "direct_d1_tps": "%.2f" % e["dio_r1"]}


def recompute():
    xv, xc = load_module("xover"), load_module("xover_c")
    runs = []
    for label, path, _ in SESSIONS:
        for r in read_jsonl(path):
            r = dict(r)
            r["pair"] = "%s:%s" % (label, r.get("pair"))  # pair names repeat across sessions; prefix as merge_c_sessions.py does
            r["session"] = label
            runs.append(r)
    sessions = {"enc": {}, "q3ks": {}}
    for r in runs:
        if r.get("valid") and r.get("kind") == "pair":
            key = "enc" if r.get("model", "enc") == "enc" and r.get("phase") in xc.Q4_PHASES else ("q3ks" if r.get("model") == "q3ks" and r.get("phase") == "Q3" else None)
            if key:
                sessions[key].setdefault(r["limit"], set()).add(r["session"])
    s4 = xc.summarize(xc.pairs_by_limit(runs, xc.Q4_PHASES))
    s3 = xc.summarize(xc.pairs_by_limit(runs, ("Q3",), model="q3ks"))
    s6 = xv.summarize(xv.pairs_by_limit(xv.load_runs(), Q6_PHASES))
    out = []
    for quant, table, key in (("Q4_K_M", s4, "enc"), ("Q6_K", s6, None), ("Q3_K_S", s3, "q3ks")):
        for limit, e in sorted(table.items()):
            out.append(row(quant, limit, e, sessions[key].get(limit, set()) if key else set()))
    return out


def provenance():
    """For every CSV row: which input file(s) and which valid complete pairs (pair id, as stored in the file) it was computed from."""
    out = {}
    sources = [("Q4_K_M", "enc", ("C", "TR"), [p for _, p, _ in SESSIONS[:3]]), ("Q3_K_S", "q3ks", ("Q3",), ["runs_c.jsonl"]),
               ("Q6_K", "enc", Q6_PHASES, ["runs.jsonl"])]
    for quant, model, phases, files in sources:
        for path in files:
            slots = {}
            for r in read_jsonl(path):
                if r.get("valid") and r.get("kind") == "pair" and r.get("model", "enc") == model and r.get("phase") in phases:
                    slots.setdefault(r["pair"], {})[r["slot"]] = r["limit"]
            for pid, sl in slots.items():
                if "A" in sl and "B" in sl:
                    out.setdefault((quant, sl["A"]), {}).setdefault(path, []).append(pid)
    return out


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compare(recomputed, published):
    """Return a list of mismatch descriptions; compares every one of the 15 CSV columns as the printed text."""
    problems = []
    if len(recomputed) != len(published):
        problems.append("row count: recomputed %d, csv %d" % (len(recomputed), len(published)))
    pub = {(r["quant"], float(r["cgroup_limit_gib"])): r for r in published}
    for r in recomputed:
        p = pub.get((r["quant"], float(r["cgroup_limit_gib"])))
        if p is None:
            problems.append("%s %s GiB: not in the csv" % (r["quant"], r["cgroup_limit_gib"]))
            continue
        for k in FIELDS:
            if k == "cgroup_limit_gib":
                continue
            if r[k] != p[k]:
                problems.append("%s %s GiB %s: recomputed %s, csv %s" % (r["quant"], r["cgroup_limit_gib"], k, r[k], p[k]))
    return problems


def main(argv):
    recomputed = recompute()
    published = read_csv(CSV_PATH)
    problems = compare(recomputed, published)
    for r in recomputed:
        print(" ".join("%s=%s" % (k, r[k]) for k in ("quant", "cgroup_limit_gib", "logged_ratio", "pairs", "d1_decode_pct", "d1_ci_low", "d1_ci_high", "d2_decode_pct", "prompt_pct")))
    if "--rows" in argv:
        prov = provenance()
        for r in recomputed:
            for path, ids in sorted(prov[(r["quant"], float(r["cgroup_limit_gib"]))].items()):
                print("ROW %s %s GiB <- %s: %d pairs: %s" % (r["quant"], r["cgroup_limit_gib"], path, len(ids), ", ".join(ids)))
    if "--write" in argv:
        with open(argv[argv.index("--write") + 1], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(recomputed)
    if problems:
        print("MISMATCH (%d):" % len(problems))
        for p in problems:
            print("  " + p)
        return 1
    print("OK: %d rows, %d columns each, all equal to figures/data/crossover.csv" % (len(recomputed), len(FIELDS)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

