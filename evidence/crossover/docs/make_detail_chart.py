#!/usr/bin/env python3
"""Detailed crossover chart for the evidence bundle docs (not the README chart).

  uvx --offline --python 3.12 --with matplotlib python evidence/crossover/docs/make_detail_chart.py [--csv FILE] [--out FILE]

Inputs (all inside the bundle or the tree it sits in):
  figures/data/crossover.csv                           the 12 published points (default: three levels above this folder)
  evidence/crossover/analysis/summary_c_combinedq3-interim-0405.json   the A/A noise-floor entry ("aa")
  evidence/crossover/runs_c.jsonl + tool/xover_c.py    pair-level values, for the outlier annotation only
Output: crossover_detail.png next to this script. Per point: cgroup limit, session, pair count and the decode speedup;
bars are the published bootstrap 95% CIs; the grey band is the A/A noise floor (the same arm against itself, Q4_K_M at 8 GiB).
No line joins points: the sessions differ, so no curve is drawn or fitted."""
import argparse
import csv
import json
import math
import os
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.dirname(HERE)
sys.dont_write_bytecode = True
sys.path.insert(0, BUNDLE)

QUANTS = (("Q4_K_M", "Q4_K_M (official Qwen file)", "#0072B2", "o"), ("Q6_K", "Q6_K (official Qwen file)", "#D55E00", "s"),
          ("Q3_K_S", "Q3_K_S (third-party imatrix quant)", "#009E73", "^"))
SESSION_SHORT = {"S1 pre-reboot": "S1", "S2 post-reboot": "S2", "Q6_K overnight (pre-reboot boot)": "Q6 overnight", "S3 post-reboot (same boot as S2)": "S3"}
# label offsets in points, per (quant, limit); chosen so labels do not overlap
OFFSETS = {("Q4_K_M", 6.0): (0, 12, "center"), ("Q4_K_M", 7.5): (0, 11, "center"), ("Q4_K_M", 8.0): (-7, -27, "right"),
           ("Q4_K_M", 8.5): (0, 12, "center"), ("Q4_K_M", 9.0): (0, -27, "center"),
           ("Q6_K", 6.0): (0, 18, "center"), ("Q6_K", 8.0): (0, -27, "center"), ("Q6_K", 9.0): (0, 18, "center"), ("Q6_K", 10.0): (0, -27, "center"),
           ("Q3_K_S", 7.5): (0, 17, "center"), ("Q3_K_S", 8.0): (-12, 4, "right"), ("Q3_K_S", 8.5): (0, -27, "center")}


def load_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k, v in list(r.items()):
                if k not in ("quant", "session"):
                    r[k] = float(v)
            rows.append(r)
    return rows


def load_aa():
    with open(os.path.join(BUNDLE, "analysis", "summary_c_combinedq3-interim-0405.json"), encoding="utf-8") as f:
        aa = json.load(f)["aa"]
    (limit, e), = aa.items()
    return float(limit), e["n"], e["d1_pct"]


def q3_pair_values(limit):
    """Per-pair D1 (percent) for the Q3_K_S points at one limit, using the bundle's own analysis code."""
    import reproduce_csv as rc
    xc = rc.load_module("xover_c")
    pairs = xc.pairs_by_limit(rc.read_jsonl("runs_c.jsonl"), ("Q3",), model="q3ks")
    return sorted(100 * (math.exp(p["d1"]) - 1) for p in pairs[limit])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(BUNDLE, "..", "..", "figures", "data", "crossover.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "crossover_detail.png"))
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load_rows(args.csv)
    aa_limit, aa_n, (aa_pt, aa_lo, aa_hi) = load_aa()
    ink, grid = "#1f2328", "#d0d7de"
    fig = plt.figure(figsize=(13.0, 12.5), dpi=150)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.7], hspace=0.2)
    ax = fig.add_subplot(gs[0])
    tab = fig.add_subplot(gs[1])
    tab.axis('off')
    ax.set_facecolor("#ffffff")
    ax.axhspan(aa_lo, aa_hi, color="#8c959f", alpha=0.45, zorder=1)
    ax.axhline(0, color="#57606a", lw=0.8, zorder=1)
    ax.text(4.05, aa_hi + 14, "A/A noise floor: the same arm against itself (Q4_K_M, %g GiB, n=%d): %+.1f%% [%+.1f, %+.1f]"
            % (aa_limit, aa_n, aa_pt, aa_lo, aa_hi), ha="right", va="bottom", fontsize=8.5, color=ink)
    for key, label, color, marker in QUANTS:
        pts = sorted((r for r in rows if r["quant"] == key), key=lambda r: r["logged_ratio"])
        x = [r["logged_ratio"] for r in pts]
        y = [r["d1_decode_pct"] for r in pts]
        lo = [r["d1_decode_pct"] - r["d1_ci_low"] for r in pts]
        hi = [r["d1_ci_high"] - r["d1_decode_pct"] for r in pts]
        ax.errorbar(x, y, yerr=[lo, hi], fmt=marker, color=color, ecolor=color, capsize=3, markersize=8, linestyle="none", label=label, zorder=3)
        for r in pts:
            dx, dy, ha = OFFSETS[(key, r["cgroup_limit_gib"])]
            txt = "%g GiB, %s\nn=%d pairs" % (r["cgroup_limit_gib"], SESSION_SHORT[r["session"]], r["pairs"])
            ax.annotate(txt, (r["logged_ratio"], r["d1_decode_pct"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="bottom",
                        fontsize=8, color=ink, zorder=4, linespacing=1.15)
    # outlier annotation: the row whose upper CI bound is far above its median
    out = max(rows, key=lambda r: r["d1_ci_high"] / r["d1_decode_pct"])
    vals = q3_pair_values(out["cgroup_limit_gib"]) if out["quant"] == "Q3_K_S" else []
    rest = vals[:-1]
    note = ("outlier: one pair at %+.1f%%, the other %d pairs span %+.1f to %+.1f%%.\nThe median (%+.1f%%) is not moved by it;\nthe upper end of the bootstrap CI is that single pair."
            % (out["d1_ci_high"], len(rest), min(rest), max(rest), out["d1_decode_pct"])) if rest else "outlier: upper CI bound far above the median"
    ax.annotate(note, (out["logged_ratio"], out["d1_ci_high"]), xytext=(1.62, 640), textcoords="data", fontsize=8, color=ink, va="top", ha="left",
                arrowprops={"arrowstyle": "->", "color": ink, "lw": 0.9}, bbox={"boxstyle": "round,pad=0.35", "fc": "#fff8c5", "ec": "#bf8700", "lw": 0.8}, zorder=5)
    cols = ["quant", "session", "limit GiB", "logged ratio", "pairs", "D1 decode % [95% CI]", "pairs faster", "D2 decode %", "prompt %", "mmap / direct D1 t/s"]
    cells = [[r["quant"], SESSION_SHORT[r["session"]], "%g" % r["cgroup_limit_gib"], "%.2f" % r["logged_ratio"], "%d" % r["pairs"],
              "%+.1f [%+.1f, %+.1f]" % (r["d1_decode_pct"], r["d1_ci_low"], r["d1_ci_high"]), "%d of %d" % (r["direct_faster_pairs"], r["pairs"]),
              "%+.1f" % r["d2_decode_pct"], "%+.1f" % r["prompt_pct"], "%.2f / %.2f" % (r["mmap_d1_tps"], r["direct_d1_tps"])] for r in rows]
    t = tab.table(cellText=cells, colLabels=cols, loc="upper center", cellLoc="center",
                  colWidths=[0.075, 0.1, 0.065, 0.08, 0.055, 0.2, 0.08, 0.085, 0.07, 0.15])
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1.0, 1.55)
    colors = {k: c for k, _, c, _ in QUANTS}
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor(grid)
        if i == 0:
            cell.set_facecolor("#f6f8fa")
            cell.set_text_props(weight="bold", color=ink)
        elif j == 0:
            cell.set_text_props(color=colors[cells[i - 1][0]], weight="bold")
    ax.set_xlim(1.2, 4.1)
    ax.set_ylim(-30, 760)
    ax.set_xlabel("Expert-to-memory ratio (higher means tighter memory)", color=ink)
    ax.set_ylabel("Direct I/O decode speedup vs mmap (%)", color=ink)
    ax.set_title("Direct I/O vs mmap, decode speedup per cgroup limit: sessions, pair counts, noise floor", color=ink, fontsize=11)
    ax.grid(True, color=grid, lw=0.6, zorder=0)
    ax.tick_params(colors=ink)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    foot = ("Decode on a 64-token generation. Sessions: S1 pre-reboot (Q4_K_M 6 to 8 GiB), S2 post-reboot (Q4_K_M 8.5 and 9 GiB), S3 post-reboot, same boot as S2 (Q3_K_S), "
            "Q6 overnight (earlier pre-reboot boot). Bars and brackets are the published bootstrap 95% CIs of the median over pairs. The sessions differ (post-reboot direct I/O decode is "
            "about 10.1 vs about 8.1 t/s pre-reboot), so no line joins the points. Measured on the project's machine.")
    fig.text(0.02, 0.012, "\n".join(textwrap.wrap(foot, 190)), fontsize=7.5, color="#57606a", va="bottom")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.96, bottom=0.075)
    fig.savefig(args.out, dpi=150, metadata={"Software": None})
    print("wrote", os.path.relpath(args.out))


if __name__ == "__main__":
    main()
