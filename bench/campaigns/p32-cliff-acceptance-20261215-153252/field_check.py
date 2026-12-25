"""Field check for the Phase 32 acceptance replay (item 32), read-only.

Prints, for the first record of each real crexp log, which of the keys
cliff_warning.normalize() looks for are present at the top level and where the zram
and page-cache values actually sit. Nothing is estimated; only recorded keys are read.

Usage: python field_check.py OUTFILE LOG [LOG ...]
"""
import json
import os
import sys

TOP_ZRAM = ("zram_used_bytes", "zram_used_b", "zram_used", "zram", "zram_orig_b", "zram_compr_b")
TOP_CACHE = ("page_cache_bytes", "page_cache_b", "cached_bytes", "cached", "page_cache", "cached_kb")
TOP_TS = ("ts", "t", "time")
TOP_TTFT = ("ttft_s", "ttft", "ttft_ms", "prompt_ms", "ttft_s_baseline")


def main(argv):
    out = argv[1]
    lines = ["field check: what cliff-replay can read at the top level of each real log",
             ""]
    for path in argv[2:]:
        rec = None
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    break
        lines.append(path)
        if rec is None:
            lines.append("  no records")
            continue
        for name, keys in (("timestamp", TOP_TS), ("zram used", TOP_ZRAM),
                           ("page cache", TOP_CACHE), ("ttft", TOP_TTFT)):
            hit = [k for k in keys if k in rec]
            lines.append("  %-11s top-level keys tried: %s" % (name, ", ".join(keys)))
            lines.append("  %-11s found at top level: %s" % ("", ", ".join(hit) if hit else "NONE"))
        nested = rec.get("host_before")
        if isinstance(nested, dict):
            lines.append("  zram / cache values are nested one level down under host_before:"
                         " " + ", ".join(sorted(nested)))
            lines.append("  recorded values in that snapshot: zram_memused_B=%s zram_orig_B=%s "
                         "Cached_kB=%s" % (nested.get("zram_memused_B"),
                                           nested.get("zram_orig_B"),
                                           nested.get("Cached_kB")))
        lines.append("")
    text = "\n".join(lines) + "\n"
    with open(out, "x") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
