"""Read-only exploration of the derived crexp session logs for item 32.

For each session print per-sample: index, t, zram MiB, zram fill rate over last 5
samples (MiB/s), page cache drain rate (MiB/s), ttft s, and episode markers.
Purpose: see what signal exists before ttft slowdown episodes, especially in the
cr0 sessions where the built rate rule never fires and zram never reaches amber.
"""
import os
import sys

from saint_observer import cliff_warning as cw

MiB = 1024 ** 2


def load(path):
    with open(path) as f:
        return [cw.normalize({}) or __import__("json").loads(l) for l in f if l.strip()]


def main(argv):
    root = argv[1]
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if not os.path.isdir(p):
            continue
        for name in sorted(os.listdir(p)):
            if name.startswith("_") or not name.endswith(".jsonl"):
                continue
            with open(os.path.join(p, name)) as f:
                import json
                raw = [json.loads(l) for l in f if l.strip()]
            norm = cw.normalize(raw)
            eps = {i for i, _ in cw.ttft_episodes(norm)}
            print("== %s/%s  samples=%d episodes=%d" % (d, name, len(norm), len(eps)))
            zmax = max((s[1] or 0) for s in norm) / MiB
            print("   zram max %.1f MiB" % zmax)
            for i, s in enumerate(norm):
                ts, z, c, t = s
                sub = norm[:i + 1]
                zr, dr = cw._rates(sub, w=5)
                mark = " EP" if i in eps else ""
                print("   %3d t=%8.1f z=%8.1fMiB zr=%8.2fMiB/s dr=%8.2fMiB/s ttft=%7.3f%s"
                      % (i, ts if ts is not None else -1,
                         (z or 0) / MiB,
                         zr / MiB if zr is not None else -999,
                         dr / MiB if dr is not None else -999,
                         t if t is not None else -1, mark))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
