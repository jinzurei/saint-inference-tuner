"""Read-only flattener for the Phase 32 acceptance replay (item 32).

The crexp run logs carry the zram and page-cache readings one level down, inside
host_before / host_after, under the driver's own key names. The cliff replay reads
top-level keys (ts, zram_used_bytes, page_cache_bytes, ttft_s), so this script copies
the recorded values into that documented shape. Nothing is estimated, interpolated or
invented: every value is taken verbatim from one recorded snapshot of one request, and
the source logs are opened read-only and never written.

Mapping (one sample per request, using the snapshot taken before that request):
  ts                <- t
  zram_used_bytes   <- host_before.zram_memused_B   (mm_stat mem_used_total, the same
                                                     quantity observer.zram_used_b reads)
  page_cache_bytes  <- host_before.Cached_kB * 1024 (KiB to bytes)
  ttft_s            <- ttft_s
  label, kind, prompt_n, cache_n are copied along for provenance and are ignored by
  normalize(). The complete host_before mapping is preserved verbatim as well, so
  already-recorded host counters remain available for later evidence-based analysis.

Usage: python flatten_crexp.py INPUT.jsonl OUTDIR
Writes OUTDIR/<label>.jsonl per session and OUTDIR/_all_sessions.jsonl (every session,
sorted by t, label kept).
"""
import json
import os
import sys

KIB = 1024


def flatten_record(rec):
    """Map one raw request record without discarding its recorded host snapshot."""
    label = rec.get("label") or "unlabeled"
    before = rec.get("host_before")
    if not isinstance(before, dict):
        return None
    if "zram_memused_B" not in before or "Cached_kB" not in before:
        return None
    return {
        "ts": rec.get("t"),
        "zram_used_bytes": before.get("zram_memused_B"),
        "page_cache_bytes": (before.get("Cached_kB") * KIB
                             if before.get("Cached_kB") is not None else None),
        "ttft_s": rec.get("ttft_s"),
        "label": label,
        "kind": rec.get("kind"),
        "prompt_n": rec.get("prompt_n"),
        "cache_n": rec.get("cache_n"),
        "host_before": before,
    }


def flatten(path):
    sessions = {}
    order = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            sample = flatten_record(rec)
            if sample is None:
                continue
            label = sample["label"]
            if label not in sessions:
                sessions[label] = []
                order.append(label)
            sessions[label].append(sample)
    for label in sessions:
        sessions[label].sort(key=lambda s: (s["ts"] is None, s["ts"]))
    return sessions, order


def write_jsonl(path, samples):
    with open(path, "x") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    src, outdir = argv[1], argv[2]
    os.makedirs(outdir, exist_ok=False)
    sessions, order = flatten(src)
    if not sessions:
        print("no usable records in %s" % src)
        return 1
    for label in order:
        write_jsonl(os.path.join(outdir, label + ".jsonl"), sessions[label])
    all_samples = [s for label in order for s in sessions[label]]
    all_samples.sort(key=lambda s: (s["ts"] is None, s["ts"]))
    write_jsonl(os.path.join(outdir, "_all_sessions.jsonl"), all_samples)
    print("%s -> %d sessions, %d samples, %d files" % (src, len(order), len(all_samples),
                                                       len(order) + 1))
    for label in order:
        print("  %-18s %d samples" % (label, len(sessions[label])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
