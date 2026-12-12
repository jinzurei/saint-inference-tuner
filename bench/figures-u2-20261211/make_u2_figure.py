#!/usr/bin/env python3
"""Update 2 two-panel comparison figure (Laplace, RTX 5060 Ti 16 GB, Qwen4-35B-A3B).

Every bar is read from a summary.json under bench/ at draw time; nothing is
typed in by hand. The expected numbers in ROWS are only a cross-check: the
script stops (exit 1) when a file disagrees with them by more than 0.05.

  python3 bench/figures-u2-20261211/make_u2_figure.py [--out DIR]

Writes update2-two-panel.png, update2-two-panel.svg and figure-data.json into
a NEW output folder (default: this folder). It refuses to overwrite.
Needs matplotlib. Deletes nothing.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# (panel, label, decode src, svgjs src or None, expected decode, prefill, svgjs, changes output)
ROWS = [
    (1, "Base\nstock llama.cpp b12977",
     "bench/graph-baseline-20261210-gpu3/base/summary.json", None, 33.7, 331.0, None, False),
    (1, "Update 1\ncrossover + 3 GiB expert cache",
     "bench/speedup-p22-20261211/u1-control-scoped-nohigh/summary.json", None, 38.09, 471.1, None, False),
    (1, "Update 2\nik_llama.cpp Q4_K_M\n-ncmoe 14, KV q8_0",
     "bench/speedup-p23-20261211/ikd-ncm14-kvq8/summary.json", None, 63.47, 1014.2, None, True),
    (2, "ik_llama.cpp Q4_K_M\n-ncmoe 14, KV q8_0",
     "bench/speedup-p23-20261211/ikd-ncm14-kvq8/summary.json",
     "bench/speedup-p25-20261211/ik-q4km-ncm14-kvq8-ref-b-svgjs/summary.json", 63.47, 1014.2, 63.46, True),
    (2, "llama.cpp b12977\nNVFP4 -ncmoe 12",
     "bench/speedup-p25-20261211/sb-nvfp4-ncm12/summary.json",
     "bench/speedup-p25-20261211/sb-nvfp4-ncm12-svgjs/summary.json", 55.99, 1233.5, 57.39, True),
    (2, "ik_llama.cpp NVFP4\n--defer-ple -ncmoe 14",
     "bench/speedup-p26-20261211/ik-nvfp4-dple-ncm14/summary.json",
     "bench/speedup-p26-20261211/ik-nvfp4-dple-ncm14-svgjs/summary.json", 59.03, 1008.7, 59.10, True),
    (2, "NVFP4 -ncmoe 18 + DFlash2\nn-max 4, p-min 0.5",
     "bench/speedup-p25-20261211/sb-nvfp4-ncm18-df2-n4-pmin05/summary.json",
     "bench/speedup-p25-20261211/sb-nvfp4-ncm18-df2-n4-pmin05-svgjs/summary.json", 49.36, 472.6, 69.43, True),
]

SHORT = {r[1]: s for r, s in zip(ROWS[3:], ["ik_llama\nQ4_K_M", "llama.cpp\nNVFP4", "ik_llama\nNVFP4\ndefer-ple", "NVFP4\n+DFlash2"])}

COLORS = {1: ["#9aa5b1", "#5b7fa6", "#c9a227"], 2: ["#c9a227", "#3f7f6e", "#7a5ea8", "#b5523b"]}


def load(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


def collect():
    out, problems = [], []
    for panel, label, src, svg, e_dec, e_pre, e_svg, changes in ROWS:
        d = load(src)
        dec, pre = d["decode_tps_median_all"], d["prompt_tps_median_long"]
        svgv = load(svg)["decode_tps_median"] if svg else None
        for name, got, want in (("decode", dec, e_dec), ("prefill", pre, e_pre), ("svgjs", svgv, e_svg)):
            if want is not None and abs(got - want) > 0.05:
                problems.append("%s %s: file %.3f vs expected %.2f" % (label.replace("\n", " "), name, got, want))
        out.append({"panel": panel, "label": label.replace("\n", " "), "decode_tps": dec,
                    "long_prefill_tps": pre, "svgjs_tps": svgv, "changes_output": changes,
                    "source": src, "svgjs_source": svg})
    return out, problems


def draw(rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(14, 10.5), dpi=200)
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.15], hspace=0.62, wspace=0.9)
    p1 = [r for r in rows if r["panel"] == 1]
    p2 = [r for r in rows if r["panel"] == 2]

    def bars(ax, items, key, title, colors, fmt="%.2f"):
        vals = [r[key] for r in items]
        xs = range(len(items))
        b = ax.bar(xs, vals, color=colors[:len(items)], edgecolor="#222222", linewidth=0.6, width=0.68)
        for rect, r in zip(b, items):
            if r["changes_output"]:
                rect.set_hatch("///")
        top = max(vals)
        for x, v, r in zip(xs, vals, items):
            ax.text(x, v + top * 0.015, r["shown"][key], ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylim(0, top * 1.16)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([r["tick"] for r in items], fontsize=7.6)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel("tokens per second")
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)

    for r, src in zip(rows, ROWS):
        r["tick"] = src[1] if r["panel"] == 1 else SHORT[src[1]]
        r["shown"] = {}
        for key, want in (("decode_tps", src[4]), ("long_prefill_tps", src[5]), ("svgjs_tps", src[6])):
            if r[key] is not None:
                r["shown"][key] = "%.1f" % r[key] if key == "long_prefill_tps" else "%.2f" % r[key]
    a1 = fig.add_subplot(gs[0, 0:3])
    a2 = fig.add_subplot(gs[0, 3:6])
    bars(a1, p1, "decode_tps", "Decode", COLORS[1])
    bars(a2, p1, "long_prefill_tps", "Long prefill (about 3.4k-token prompt)", COLORS[1], "%.1f")
    b, u1, u2 = p1
    fig.text(0.5, 0.955, "Panel 1. Same Qwen4-35B-A3B Q4_K_M file, RTX 5060 Ti 16 GB: Base vs Update 1 vs Update 2",
             ha="center", fontsize=12.5, fontweight="bold")
    fig.text(0.5, 0.932, "Update 2 vs Update 1: decode +%.1f%%, long prefill %.2fx.   Update 2 vs Base: decode +%.1f%%, long prefill %.2fx."
             % ((u2["decode_tps"] / u1["decode_tps"] - 1) * 100, u2["long_prefill_tps"] / u1["long_prefill_tps"],
                (u2["decode_tps"] / b["decode_tps"] - 1) * 100, u2["long_prefill_tps"] / b["long_prefill_tps"]),
             ha="center", fontsize=9.5, color="#333333")

    a3 = fig.add_subplot(gs[1, 0:2])
    a4 = fig.add_subplot(gs[1, 2:4])
    a5 = fig.add_subplot(gs[1, 4:6])
    bars(a3, p2, "decode_tps", "Decode (graph-v1 mix)", COLORS[2])
    bars(a4, p2, "long_prefill_tps", "Long prefill", COLORS[2], "%.1f")
    bars(a5, p2, "svgjs_tps", "Decode on the SVG+JS prompt (1024 tokens)", COLORS[2])
    fig.text(0.5, 0.468, "Panel 2. Full Saint engine swap, RTX 5060 Ti 16 GB (Q4_K_M and stock NVFP4 weights)",
             ha="center", fontsize=12.5, fontweight="bold")

    leg = [Patch(facecolor=c, edgecolor="#222222", hatch="///", label=r["label"]) for c, r in zip(COLORS[2], p2)]
    leg.append(Patch(facecolor="white", edgecolor="#222222", hatch="///",
                     label="hatched = changes output: opt-in, tokens can differ from stock llama.cpp"))
    fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, -0.045), frameon=False, fontsize=8.8, ncol=2)
    fig.text(0.5, -0.085,
             "Laplace: RTX 5060 Ti 16 GB, 14 GiB RAM. Greedy, ctx 8192, one request at a time. Base is 3 reps (graph-v1); "
             "other bars are 2 reps, each server in a MemoryMax=10G scope.\nEvery bar is read from a summary.json under bench/. "
             "Stock weights only, zero weight edits. Numbers from different GPU windows are close but not strictly comparable.",
             ha="center", fontsize=7.8, color="#444444")
    png = os.path.join(out_dir, "update2-two-panel.png")
    svg = os.path.join(out_dir, "update2-two-panel.svg")
    for p in (png, svg):
        if os.path.exists(p):
            raise SystemExit("refusing to overwrite " + p)
    fig.savefig(png, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(svg, bbox_inches="tight", metadata={"Date": None, "Creator": None})
    return png, svg


def main(argv):
    out_dir = HERE
    if "--out" in argv:
        out_dir = argv[argv.index("--out") + 1]
    rows, problems = collect()
    if problems:
        print("\n".join(problems))
        return 1
    os.makedirs(out_dir, exist_ok=True)
    data = os.path.join(out_dir, "figure-data.json")
    if os.path.exists(data):
        raise SystemExit("refusing to overwrite " + data)
    png, svg = draw(rows, out_dir)
    with open(data, "x") as f:
        json.dump([{k: v for k, v in r.items() if k not in ("tick", "shown")} for r in rows], f, indent=1)
    print(png)
    print(svg)
    print(data)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
