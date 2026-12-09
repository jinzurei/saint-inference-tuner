#!/usr/bin/env python3
"""combine the Phase C sessions (read-only on every input) into a combined benefit-vs-ratio table and bracket call.

usage: python3 tool/merge_c_sessions.py [--tag NAME]
  inputs (never modified):
    archive/c-daytime-2026-12-07/runs_c.jsonl   pre-reboot daytime session (13:29-16:03)
    archive/c-g3-2026-12-07/runs_c.jsonl       pre-reboot g3 session (16:07-16:33, same boot)
    archive/c-g4-2026-12-07/runs_c.jsonl       post-reboot gen-4 session (only L8.5 / L9 / A/A), 18:49-19:41
    runs_c.jsonl                               post-reboot gen-5 Q3_K_S session (unsloth THIRD-PARTY quant), 2026-12-08, same boot as g4 (if present)
    runs.jsonl                                 Phase A/B Q6_K (for the combined table)
  outputs (never overwritten; if the name exists the script stops):
    analysis/summary_c_combined<TAG>.json, STATUS_C_COMBINED<TAG>.md
Pair names are prefixed with the session label so identical pair names from different sessions are separate pairs.
(2026-12-08): g4 moved to its archive, Q3 session added, session labels on every row, Q3 per-point classification and bracket outcome.

"""
import os, sys, json, importlib.util, datetime as dt

P = os.environ.get("XOVER_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("xc", f"{P}/tool/xover_c.py")
xc = importlib.util.module_from_spec(spec); spec.loader.exec_module(xc)

# (label, path, description, boot)
SESSIONS = [
    ("daytime", "archive/c-daytime-2026-12-07/runs_c.jsonl", "pre-reboot daytime session, 2026-12-07 13:29-16:03 MST", "pre-reboot"),
    ("g3", "archive/c-g3-2026-12-07/runs_c.jsonl", "pre-reboot g3 session, 2026-12-07 16:07-16:33 MST (same boot as daytime)", "pre-reboot"),
    ("g4", "archive/c-g4-2026-12-07/runs_c.jsonl", "post-reboot gen-4 session, 2026-12-07 18:49-19:41 MST (only L8.5 and L9 plus A/A)", "post-reboot"),
    ("q3", "runs_c.jsonl", "post-reboot gen-5 Q3_K_S session (unsloth THIRD-PARTY quant), 2026-12-08 from 00:12 MST, same boot as g4", "post-reboot"),
]
BOOT = {l: b for l, _, _, b in SESSIONS}
ASSEMBLY_NOTE = ("The Q4_K_M sweep is assembled from two sessions separated by a reboot: the pre-reboot session of 2026-12-07 "
                 "(daytime 13:29-16:03 plus the g3 continuation 16:07-16:33, same boot; daytime points from archive/c-daytime-2026-12-07/, "
                 "g3 points from archive/c-g3-2026-12-07/) and the post-reboot gen-4 session (archive/c-g4-2026-12-07/). "
                 "The Q3_K_S arm (unsloth, third quant) is a later session on the post-reboot boot (runs_c.jsonl).")
ENV_NOTE = ("Required: the two ends of the bound come from different environments "
            "(ngxson's libvirt VM with RAM limits: mmap wins at 1.42x; this bare-metal rig with cgroup limits).")
CONFOUND_NOTE = ("Session confound: post-reboot direct-I/O decode (D1) is ~10.1 t/s vs ~8.1 t/s pre-reboot at similar limits, so differences in % gain "
                 "between pre- and post-reboot points are partly a session effect; no curve is drawn across sessions.")

def load(path):
    full = path if os.path.isabs(path) else f"{P}/{path}"
    if not os.path.exists(full): return None
    return [json.loads(l) for l in open(full) if l.strip()]

def cls(e):
    lo, hi = e["d1"][1], e["d1"][2]
    return "win" if lo > 0 else ("loss" if hi < 0 else "tie")

def sess_of(runs, model, phases, kind="pair"):
    d = {}
    for r in runs:
        if r.get("model", "enc") == model and r.get("phase") in phases and r.get("kind") == kind and r.get("valid"):
            d.setdefault(r["limit"], set()).add(r["session"])
    return {L: sorted(v) for L, v in d.items()}

def lab(ss): return " + ".join(f"{s} ({BOOT[s]})" for s in ss) if ss else "?"

def main():
    tag = ""
    if "--tag" in sys.argv: tag = sys.argv[sys.argv.index("--tag") + 1]
    out_json = f"{P}/analysis/summary_c_combined{tag}.json"; out_md = f"{P}/STATUS_C_COMBINED{tag}.md"
    for o in (out_json, out_md):
        if os.path.exists(o): print(f"refusing to overwrite existing {o}"); sys.exit(2)

    runs, sess_info = [], []
    for label, path, desc, boot in SESSIONS:
        rs = load(path)
        if rs is None:
            sess_info.append({"session": label, "boot": boot, "path": path, "desc": desc, "present": False}); continue
        for r in rs:
            r = dict(r); r["pair"] = f"{label}:{r.get('pair')}"; r["session"] = label; runs.append(r)
        sess_info.append({"session": label, "boot": boot, "path": path, "desc": desc, "present": True, "runs": len(rs),
                          "valid": sum(1 for r in rs if r.get("valid")), "aborted": sum(1 for r in rs if r.get("abort"))})

    S4 = xc.summarize(xc.pairs_by_limit(runs, xc.Q4_PHASES)) or {}
    S3 = xc.summarize(xc.pairs_by_limit(runs, ("Q3",), model="q3ks")) or {}
    aa = xc.summarize(xc.pairs_by_limit(runs, ("AA",), kind="aa"))
    s4s = sess_of(runs, "enc", xc.Q4_PHASES); s3s = sess_of(runs, "q3ks", ("Q3",)); aas = sess_of(runs, "enc", ("AA",), kind="aa")
    q3auto = [r for r in runs if r.get("model") == "q3ks" and r.get("kind") == "auto"]
    dec, txt, ties = xc.q3_open_decision(runs)
    cb = xc.combined_table(S4, S3)
    per_session = {}
    for label, _, _, _ in SESSIONS:
        sub = [r for r in runs if r.get("session") == label]
        if sub:
            per_session[label] = {"Q4_K_M": {f"{L:g}": len(v) for L, v in xc.pairs_by_limit(sub, xc.Q4_PHASES).items()},
                                  "Q3_K_S": {f"{L:g}": len(v) for L, v in xc.pairs_by_limit(sub, ("Q3",), model="q3ks").items()}}
    # bracket over all decisive points (>= 3 valid pairs), both quants
    pts = [("Q4_K_M", L, e) for L, e in S4.items() if e["n"] >= 3] + [("Q3_K_S", L, e) for L, e in S3.items() if e["n"] >= 3]
    pts.sort(key=lambda x: x[2]["ratio"])
    c = {f"{q}@{L:g}": cls(e) for q, L, e in pts}
    losses = [(q, L, e) for q, L, e in pts if cls(e) == "loss"]; wins = [(q, L, e) for q, L, e in pts if cls(e) == "win"]; tiesall = [(q, L, e) for q, L, e in pts if cls(e) == "tie"]
    if losses:
        hi_loss = max(losses, key=lambda x: x[2]["ratio"]); above = [w for w in wins if w[2]["ratio"] > hi_loss[2]["ratio"]]
        lo_win = min(above, key=lambda x: x[2]["ratio"]) if above else None
        btxt = (f"CLOSED on this rig: direct loses at {hi_loss[0]} L={hi_loss[1]:g} ({hi_loss[2]['ratio']:.2f}x) and wins at {lo_win[0]} L={lo_win[1]:g} ({lo_win[2]['ratio']:.2f}x); "
                f"crossover between {hi_loss[2]['ratio']:.2f}x and {lo_win[2]['ratio']:.2f}x" if lo_win else f"direct loses at {hi_loss[0]} L={hi_loss[1]:g} ({hi_loss[2]['ratio']:.2f}x) with no win above it")
    elif pts and not tiesall:
        btxt = f"OPEN: direct wins at every point (both quants) down to {pts[0][2]['ratio']:.2f}x ({pts[0][0]} L={pts[0][1]:g}); crossover on this rig is below that (ngxson's VM: mmap wins at 1.42x)"
    elif pts:
        btxt = "TIE(S) at " + ", ".join(f"{q} L={L:g} ({e['ratio']:.2f}x)" for q, L, e in tiesall) + "; wins elsewhere. A tie is a CI that includes 0 (neither side decisive)."
    else: btxt = "no points"
    q3state = "Q3_K_S session not present yet" if not any(s_["session"] == "q3" and s_["present"] for s_ in sess_info) else f"Q3_K_S points: {', '.join('L=%g %.2fx n=%d' % (L, e['ratio'], e['n']) for L, e in S3.items()) or 'none complete yet'}"
    bracket = {"q4km_decision": dec, "q4km_text": txt, "ties": ties, "classification": c, "bracket_text": btxt, "q3": q3state}
    out = {"t": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "assembly_note": ASSEMBLY_NOTE, "environment_note": ENV_NOTE, "confound_note": CONFOUND_NOTE,
           "sessions": sess_info, "valid_pairs_by_session_and_limit": per_session, "q4km_by_limit": S4, "q4km_sessions": {f"{L:g}": v for L, v in s4s.items()},
           "q3ks_by_limit": S3, "q3ks_sessions": {f"{L:g}": v for L, v in s3s.items()}, "q3ks_auto_runs": [{k: r.get(k) for k in ("id", "valid", "limit", "ratio", "mode_line", "why")} for r in q3auto],
           "aa": aa, "aa_sessions": {f"{L:g}": v for L, v in aas.items()}, "bracket_call": bracket, "combined_benefit_vs_ratio": cb}
    with open(out_json, "x") as f: json.dump(out, f, indent=1, default=str)

    def row(L, e, ss):
        return f"| {lab(ss)} | {L:g} | {e['ratio']:.2f} | {e['n']} | {e['d1_pct'][0]:+.1f} [{e['d1_pct'][1]:+.1f}, {e['d1_pct'][2]:+.1f}] | {e['d1_pos']}/{e['n']} | {e['d2_pct'][0]:+.1f} [{e['d2_pct'][1]:+.1f}, {e['d2_pct'][2]:+.1f}] | {e['dp_pct'][0]:+.1f} | {e['mmap_r1']:.2f}/{e['dio_r1']:.2f} | {cls(e)} |"
    hdr = ["| session | limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % [95% CI] | prompt % | mmap/direct D1 t/s | call |", "|---|---|---|---|---|---|---|---|---|---|"]
    md = [f"# Saint Phase C: combined sessions ({out['t']} MST)", "", f"**{ASSEMBLY_NOTE}**", "", ENV_NOTE, "", CONFOUND_NOTE, "", "## Sessions"]
    for s_ in sess_info:
        md.append(f"- {s_['session']} ({s_['boot']}): {s_['desc']} - " + (f"{s_['valid']} valid / {s_['runs']} runs, {s_['aborted']} aborted ({s_['path']})" if s_["present"] else f"not present yet ({s_['path']})"))
    md.append(f"- valid pairs by session and limit: {json.dumps(per_session)}")
    md += ["", "## Q4_K_M (official Qwen/Qwen3-30B-A3B-GGUF) by limit: positive % = direct I/O faster"] + hdr
    md += [row(L, e, s4s.get(L)) for L, e in S4.items()]
    for L, e in aa.items():
        md.append(f"- A/A noise floor at {L:g} GiB ({lab(aas.get(L))}): D1 {e['d1_pct'][0]:+.1f}% [{e['d1_pct'][1]:+.1f}, {e['d1_pct'][2]:+.1f}] n={e['n']}")
    md += ["", "## Q3_K_S (THIRD QUANT: unsloth/Qwen3-30B-A3B-GGUF, imatrix; not the official Qwen file) by limit"]
    md += (hdr + [row(L, e, s3s.get(L)) for L, e in S3.items()]) if S3 else ["- no complete Q3_K_S pairs yet"]
    for r in q3auto: md.append(f"- Q3 auto-heuristic run {r.get('id')}: valid {r.get('valid')}, ratio {r.get('ratio')}, why {r.get('why')}")
    md += ["", "## Bracket", f"- Q4_K_M decision (rules): **{dec}** - {txt}", f"- per-point calls: {json.dumps(c)}", f"- **{btxt}**", f"- {q3state}"]
    md += ["", "## Combined benefit-vs-ratio (decode D1, direct vs mmap), sorted by logged ratio (internal only; fits are NOT for the post: points come from different sessions)",
           "| quant | source | ratio | L GiB | n | D1 % [95% CI] | D2 % | prompt % | mmap/direct D1 t/s |", "|---|---|---|---|---|---|---|---|---|"]
    for r in cb["rows"]:
        md.append(f"| {r['quant']} | {r['source']} | {r['ratio']:.2f} | {r['limit']:g} | {r['n']} | {r['d1_pct'][0]:+.1f} [{r['d1_pct'][1]:+.1f}, {r['d1_pct'][2]:+.1f}] | {r['d2_pct'][0]:+.1f} | {r['dp_pct'][0]:+.1f} | {r['mmap_r1']:.2f}/{r['dio_r1']:.2f} |")
    for k, v in cb["fits"].items():
        md.append(f"- fit {k} (internal): " + (f"D1 = {v['a']:+.3f} + {v['b']:.3f} ln(ratio), R2 {v['r2']:.3f}, n_points {v['n']}" if v else "n/a"))
    for o in cb["same_ratio_overlaps"]: md.append(f"- same-ratio overlap: {o}")
    with open(out_md, "x") as f: f.write("\n".join(md) + "\n")
    print(out_json); print(out_md); print(btxt)

if __name__ == "__main__":
    main()
