"""Fresh replay of the current default CliffWarn straight from the ORIGINAL
Dec 5 2026 crexp records (read-only), same flattening as replay_raw.py:
  ts=t (request start), zram=host_before.zram_memused_B,
  cache=host_before.Cached_kB*1024, ttft=ttft_s.
Confirms the amber-3GiB baseline quoted in CLIFF-KIND-20261216-0843.md on the
current branch code. Writes replay_fresh.txt (exclusive create).
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "src"))
from saint_observer import cliff_warning as cw  # noqa: E402

GIB = 1024 ** 3
CREXP = "/home/jin/models/qwen4/saint-stage-2026-12-05/crexp"


def load(name):
    sessions = defaultdict(list)
    with open(os.path.join(CREXP, name)) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                sessions[r["label"]].append(r)
    for lab in sessions:
        sessions[lab].sort(key=lambda r: r["t"])
    return sessions


def flat(r):
    return {"ts": r["t"],
            "zram_used_bytes": r["host_before"]["zram_memused_B"],
            "page_cache_bytes": r["host_before"]["Cached_kB"] * 1024,
            "ttft_s": r["ttft_s"]}


def main():
    tot = dict(episodes=0, early=0, late=0, missed=0, false_alarms=0)
    lines = ["== fresh replay of default CliffWarn from ORIGINAL records, amber 3 GiB =="]
    for name in ("runs_prefix.jsonl", "runs_heavy.jsonl"):
        for lab in sorted(load(name)):
            res = cw.replay([flat(r) for r in load(name)[lab]], threshold_b=3 * GIB)
            for k in tot:
                tot[k] += res[k]
            lines.append("  %-18s %s" % (lab, json.dumps(
                {k: res[k] for k in tot}, sort_keys=True)))
    lines.append("  TOTAL %s" % json.dumps(tot, sort_keys=True))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_fresh.txt")
    with open(out, "x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
