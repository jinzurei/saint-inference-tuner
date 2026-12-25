"""Pairing sensitivity check for the Phase 32 acceptance replay (item 32), read-only.

The derived sample logs pair each request's ttft with the host snapshot taken BEFORE
that request (host_before). This check repeats the same measurements with the snapshot
taken AFTER the request (host_after) to show whether the warn-versus-level-threshold
ordering depends on that choice. Only recorded values are used; nothing is estimated.

Usage: PYTHONPATH=<worktree>/src python pairing_sensitivity.py OUTFILE LOG [LOG ...]
"""
import json
import sys

from saint_observer import cliff_warning as cw

GIB = 1024 ** 3
AMBER_B = 3 * GIB
RED_B = 6 * GIB


def series(path, side, label=None):
    out = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if label is not None and rec.get("label") != label:
            continue
        snap = rec.get(side)
        if not isinstance(snap, dict):
            continue
        out.append({"ts": rec.get("t"),
                    "zram_used_bytes": snap.get("zram_memused_B"),
                    "page_cache_bytes": snap.get("Cached_kB") * 1024
                    if snap.get("Cached_kB") is not None else None,
                    "ttft_s": rec.get("ttft_s"),
                    "label": rec.get("label")})
    out.sort(key=lambda s: (s["ts"] is None, s["ts"]))
    return out


def labels(path):
    seen = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        lab = json.loads(line).get("label")
        if lab not in seen:
            seen.append(lab)
    return seen


def indices(samples):
    norm = cw.normalize(samples)
    warn_i = None
    for i in range(len(norm)):
        if cw.warn(norm[:i + 1])["warn"]:
            warn_i = i
            break
    amber_i = next((i for i, s in enumerate(norm) if s[1] is not None and s[1] >= AMBER_B), None)
    red_i = next((i for i, s in enumerate(norm) if s[1] is not None and s[1] >= RED_B), None)
    eps = cw.ttft_episodes(norm)
    res = cw.replay(samples)
    return warn_i, amber_i, red_i, eps, res


def main(argv):
    out = argv[1]
    lines = ["pairing sensitivity: host_before (used for the acceptance run) vs host_after",
             "warn / amber / red are request indices of the first signal; eps, early, "
             "missed and FA are the built replay's counts",
             ""]
    for path in argv[2:]:
        for lab in labels(path):
            b = indices(series(path, "host_before", lab))
            a = indices(series(path, "host_after", lab))
            lines.append("%s" % lab)
            lines.append("  host_before warn=%s amber=%s red=%s eps=%d early=%d missed=%d FA=%d kept=%s"
                         % (b[0], b[1], b[2], len(b[3]), b[4]["early"], b[4]["missed"],
                            b[4]["false_alarms"], b[4]["kept"]))
            lines.append("  host_after  warn=%s amber=%s red=%s eps=%d early=%d missed=%d FA=%d kept=%s"
                         % (a[0], a[1], a[2], len(a[3]), a[4]["early"], a[4]["missed"],
                            a[4]["false_alarms"], a[4]["kept"]))
            same = (b[0], b[1], b[2]) == (a[0], a[1], a[2])
            lines.append("  same warn/amber/red ordering: %s" % ("yes" if same else "NO"))
            lines.append("")
    text = "\n".join(lines) + "\n"
    with open(out, "x") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
