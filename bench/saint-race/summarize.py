#!/usr/bin/env python3
"""Print a Markdown table from one saint-race output folder (read-only).

  python3 bench/saint-race/summarize.py bench/saint-race-YYYYMMDD-HHMMSS

Laplace reference numbers (RTX 5060 Ti 16 GB, Dec 11 2026) are shown next to
yours so you can see how your card compares. Nothing is written or deleted.
"""
import json
import os
import sys

LAPLACE = {
    "base": (33.7, 331.0, None),
    "ik-q4km-ncm14": (63.47, 1014.2, 63.46),
    "nvfp4-ncm12": (55.99, 1233.5, 57.39),
    "nvfp4-ik-deferple-ncm14": (59.03, 1008.7, 59.10),
    "nvfp4-dflash2-ncm18": (49.36, 472.6, 69.43),
}


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def rows(out):
    for label in LAPLACE:
        std = _load(os.path.join(out, label, "summary.json"))
        svg = _load(os.path.join(out, label + "-svgjs", "summary.json"))
        yield (label,
               std.get("decode_tps_median_all") if std else None,
               std.get("prompt_tps_median_long") if std else None,
               svg.get("decode_tps_median") if svg else None,
               std.get("identity_across_reps") if std else None)


def fmt(v, nd=2):
    return "not run" if v is None else ("%.*f" % (nd, v))


def main(argv):
    if len(argv) != 1:
        print(__doc__)
        return 2
    out = argv[0]
    print("| config | your decode | your long prefill | your SVG+JS | same tokens every rep | Laplace decode / prefill / SVG+JS |")
    print("|---|---|---|---|---|---|")
    for label, dec, pre, svg, ident in rows(out):
        ld, lp, ls = LAPLACE[label]
        print("| %s | %s | %s | %s | %s | %s / %s / %s |" % (
            label, fmt(dec), fmt(pre, 1), fmt(svg), "n/a" if ident is None else ("yes" if ident else "no"),
            fmt(ld), fmt(lp, 1), fmt(ls)))
    print()
    print("Every config except base changes output relative to stock llama.cpp on Q4_K_M "
          "(different engine, KV q8_0, NVFP4 file or drafting), so each one is opt-in.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
