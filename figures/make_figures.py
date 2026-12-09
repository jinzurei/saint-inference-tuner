"""Regenerate the README figures that are drawn from data.

  python3 figures/make_figures.py            write figures/crossover.png (needs matplotlib)
  python3 figures/make_figures.py --check    standard library only: verify the committed PNG was made from the
                                             current data file and chart settings (exit 1 if not)

figures/architecture.svg is hand-authored and is not generated.

The PNG carries one text chunk, Description, holding a fingerprint of figures/data/crossover.csv plus the chart
settings below. --check and the test suite recompute it, so the image cannot drift from its data and settings
without a test failing, and this works without matplotlib. No other metadata is written.

Fingerprint, in detail
----------------------
PNG text chunk keyword: Description
Chunk value: the prefix "saint-inference-tuner crossover.csv + settings sha256=" followed by 64 lowercase hex
digits. The value holds only that prefix and hash: no tool version, no timestamp, no path.

The 64 hex digits are the SHA-256 of two byte strings, concatenated in this order:
  1. the exact bytes of figures/data/crossover.csv;
  2. json.dumps([SETTINGS, [list(q) for q in QUANTS]], sort_keys=True).encode("utf-8")
     (SETTINGS and QUANTS are the constants below; the annotation text is in SETTINGS["annotation"]).
No file path is hashed, so the result does not depend on where the tree lives.

To recompute the value by hand (standard library only), from the repository root, run this one line:
  python3 -c 'import hashlib,json,runpy; m=runpy.run_path("figures/make_figures.py"); h=hashlib.sha256(open("figures/data/crossover.csv","rb").read()); h.update(json.dumps([m["SETTINGS"],[list(q) for q in m["QUANTS"]]],sort_keys=True).encode("utf-8")); print(m["FINGERPRINT_PREFIX"]+h.hexdigest())'
To compare it with the Description chunk of the committed PNG:
  make figures-check        (or: python3 figures/make_figures.py --check)
This proves the PNG was written from the current data and chart settings. It does not compare pixels.
"""
import csv
import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "data", "crossover.csv")
OUT_FILE = os.path.join(HERE, "crossover.png")
FINGERPRINT_PREFIX = "saint-inference-tuner crossover.csv + settings sha256="

# Quant order, label and look. Markers only: the data comes from separate sessions, so no line joins the points.
QUANTS = (
    ("Q4_K_M", "Q4_K_M (official Qwen file)", "#0072B2", "o"),
    ("Q6_K", "Q6_K (official Qwen file)", "#D55E00", "s"),
    ("Q3_K_S", "Q3_K_S (third-party imatrix quant)", "#009E73", "^"),
)

SETTINGS = {
    "title": "Direct I/O vs mmap: decode speedup by expert-to-memory ratio",
    "xlabel": "Expert-to-memory ratio (higher means tighter memory)",
    "ylabel": "Direct I/O decode speedup vs mmap (%)",
    "figsize": [8.0, 5.0],
    "dpi": 150,
    "facecolor": "#ffffff",
    "axes_facecolor": "#ffffff",
    "text_color": "#1f2328",
    "grid_color": "#d0d7de",
    "linestyle": "none",
    "markersize": 7,
    "errorbars": "published 95% CI",
    "xlim": [1.2, 4.1],
    "ylim": [0, 760],
    "note": "Decode on a 64-token generation. Measured on the project's machine. Error bars are the published bootstrap 95% CIs.",
    # Small note on the one error bar that reaches far above the others (the published 220.6 to 700.0% interval).
    # "row" selects the data row by quant and cgroup limit; the arrow tip is the top of that row's error bar.
    "annotation": {
        "row": {"quant": "Q3_K_S", "cgroup_limit_gib": 8.0},
        "text": "wide interval from one run;\ndisclosed in the linked comment",
        "xytext": [1.72, 650.0],
        "fontsize": 8,
        "color": "#1f2328",
    },
}


def load_rows(path=DATA_FILE):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k, v in list(r.items()):
                if k not in ("quant", "session"):
                    r[k] = float(v)
            rows.append(r)
    return rows


def crossover_series(rows=None):
    """One series per quant, in QUANTS order: x = logged ratio, y = d1 decode speedup %, and the asymmetric
    error bar lengths from the published CI. This is what the chart plots."""
    rows = load_rows() if rows is None else rows
    out = []
    for key, label, color, marker in QUANTS:
        pts = sorted((r for r in rows if r["quant"] == key), key=lambda r: r["logged_ratio"])
        out.append({
            "quant": key, "label": label, "color": color, "marker": marker,
            "x": [r["logged_ratio"] for r in pts],
            "y": [r["d1_decode_pct"] for r in pts],
            "err_low": [round(r["d1_decode_pct"] - r["d1_ci_low"], 6) for r in pts],
            "err_high": [round(r["d1_ci_high"] - r["d1_decode_pct"], 6) for r in pts],
        })
    return out


def fingerprint(path=DATA_FILE):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    h.update(json.dumps([SETTINGS, [list(q) for q in QUANTS]], sort_keys=True).encode("utf-8"))
    return FINGERPRINT_PREFIX + h.hexdigest()


def png_text_chunks(path):
    """{keyword: text} for the tEXt chunks of a PNG, standard library only."""
    out = {}
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos = 8
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        if kind == b"tEXt":
            k, _, v = body.partition(b"\x00")
            out[k.decode("latin-1")] = v.decode("latin-1")
        elif kind in (b"iTXt", b"zTXt"):
            out[body.split(b"\x00", 1)[0].decode("latin-1")] = "<compressed or international text>"
        pos += 12 + length
    return out


def png_matches_data(png_path=OUT_FILE, data_path=DATA_FILE):
    return png_text_chunks(png_path).get("Description") == fingerprint(data_path)


def annotation_target(rows=None):
    """(x, y) of the arrow tip: the top of the published CI of the row named by SETTINGS["annotation"]["row"]."""
    rows = load_rows() if rows is None else rows
    want = SETTINGS["annotation"]["row"]
    hits = [r for r in rows if r["quant"] == want["quant"] and r["cgroup_limit_gib"] == want["cgroup_limit_gib"]]
    if len(hits) != 1:
        raise ValueError("annotation row not found exactly once in the data file")
    return hits[0]["logged_ratio"], hits[0]["d1_ci_high"]


def build_crossover_figure():
    """The matplotlib figure (imports matplotlib lazily; the rest of this module is standard library)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = SETTINGS
    fig, ax = plt.subplots(figsize=tuple(s["figsize"]), dpi=s["dpi"], facecolor=s["facecolor"])
    ax.set_facecolor(s["axes_facecolor"])
    for ser in crossover_series():
        ax.errorbar(ser["x"], ser["y"], yerr=[ser["err_low"], ser["err_high"]], label=ser["label"], color=ser["color"],
                    marker=ser["marker"], markersize=s["markersize"], linestyle=s["linestyle"], capsize=3, elinewidth=1.2)
    ax.set_title(s["title"], color=s["text_color"], fontsize=12)
    ax.set_xlabel(s["xlabel"], color=s["text_color"])
    ax.set_ylabel(s["ylabel"], color=s["text_color"])
    ax.set_xlim(*s["xlim"]); ax.set_ylim(*s["ylim"])
    ax.grid(True, color=s["grid_color"], linewidth=0.8)
    ax.tick_params(colors=s["text_color"])
    for spine in ax.spines.values():
        spine.set_color(s["text_color"])
    ann = s["annotation"]
    ax.annotate(ann["text"], xy=annotation_target(), xytext=tuple(ann["xytext"]),
                ha="left", va="center", fontsize=ann["fontsize"], color=ann["color"],
                arrowprops={"arrowstyle": "-", "color": ann["color"], "linewidth": 0.8,
                            "shrinkA": 3, "shrinkB": 4})
    leg = ax.legend(loc="upper right", frameon=True, facecolor=s["facecolor"], edgecolor=s["grid_color"])
    for t in leg.get_texts():
        t.set_color(s["text_color"])
    fig.text(0.5, 0.01, s["note"], ha="center", va="bottom", fontsize=8, color=s["text_color"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def write_crossover(path=OUT_FILE):
    fig = build_crossover_figure()
    # Only our fingerprint is written; Software and every other default text chunk is dropped.
    fig.savefig(path, format="png", facecolor=fig.get_facecolor(),
                metadata={"Software": None, "Description": fingerprint()})
    return path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--check-regime-day" in argv:
        ok = os.path.exists(REGIME_DAY_OUT) and regime_day_png_matches()
        print("regime-day.png matches data and settings" if ok else "regime-day.png is missing or out of date")
        return 0 if ok else 1
    if "--regime-day" in argv:
        # Optional: --data PATH (input CSV) and --out PATH (output PNG), for smoke tests outside figures/.
        data = argv[argv.index("--data") + 1] if "--data" in argv else REGIME_DAY_DATA
        out = argv[argv.index("--out") + 1] if "--out" in argv else REGIME_DAY_OUT
        if "--smoke" in argv:
            REGIME_DAY_SETTINGS["smoke_stamp"] = "SMOKE TEST, not a candidate"
        try:
            write_regime_day(out, data)
        except ImportError:
            print("matplotlib is required to regenerate figures: pip install matplotlib", file=sys.stderr)
            return 2
        print("wrote", os.path.relpath(out))
        return 0
    if "--check" in argv:
        ok = os.path.exists(OUT_FILE) and png_matches_data()
        print("crossover.png matches data and settings" if ok else "crossover.png is out of date: run make figures")
        ok_top = os.path.exists(TOP_BARS_OUT) and top_bars_png_matches()
        print("top-decode-bars.png matches data and settings" if ok_top
              else "top-decode-bars.png is missing or out of date: run make figures")
        return 0 if (ok and ok_top) else 1
    try:
        write_crossover()
        write_top_bars()
    except ImportError:
        print("matplotlib is required to regenerate figures: pip install matplotlib", file=sys.stderr)
        return 2
    print("wrote", os.path.relpath(OUT_FILE))
    print("wrote", os.path.relpath(TOP_BARS_OUT))
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Regime-day figure (figures/regime-day.png), drawn from figures/data/regime-day.csv
# (written by figures/extract_regime_day.py from live observer JSONL).
#
#   python3 figures/make_figures.py --regime-day          write figures/regime-day.png (needs matplotlib)
#   python3 figures/make_figures.py --check-regime-day   standard library only: verify the PNG fingerprint
#
# Same fingerprint scheme as crossover.png: the only PNG text chunk is Description, with the prefix below and the
# SHA-256 of the CSV bytes followed by json.dumps(REGIME_DAY_SETTINGS, sort_keys=True). No path is hashed.
# ---------------------------------------------------------------------------------------------------------------
REGIME_DAY_DATA = os.path.join(HERE, "data", "regime-day.csv")
REGIME_DAY_OUT = os.path.join(HERE, "regime-day.png")
REGIME_DAY_PREFIX = "saint-inference-tuner regime-day.csv + settings sha256="

REGIME_DAY_SETTINGS = {
    "title": "One live day of observer regime labels",
    "xlabel": "Local time of day",
    "figsize": [9.0, 3.8],
    "dpi": 150,
    "facecolor": "#ffffff",
    "axes_facecolor": "#ffffff",
    "text_color": "#1f2328",
    "grid_color": "#d0d7de",
    "lanes": [
        ["machine_use", "Machine use"],
        ["zram", "zram pressure"],
        ["engine_up", "Engine"],
    ],
    "categories": {
        "machine_use": [
            ["idle", "idle", "#c6dbef"],
            ["inference", "inference", "#0072B2"],
            ["gaming", "gaming", "#E69F00"],
            ["game-under-load", "game under load", "#D55E00"],
        ],
        "zram": [
            ["green", "green", "#009E73"],
            ["amber", "amber", "#E69F00"],
            ["red", "red", "#CC3311"],
        ],
        "engine_up": [
            ["1", "engine up", "#56B4E9"],
            ["0", "engine down", "#e6e6e6"],
        ],
    },
    "status_styles": {
        "lab_excluded": ["lab hour excluded", "#bdbdbd", "////"],
        "no_data": ["no observer data", "#f6f8fa", ""],
    },
    "unknown_color": "#f0f0f0",
    "note": "Each observer regime window is 60 seconds. Hours that contain a lab window are excluded. "
            "Provisional v0.1 labels, measured on the project's machine.",
    "smoke_stamp": "",
}


def load_regime_day(path=REGIME_DAY_DATA):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["start_s"] = float(r["start_s"])
            r["end_s"] = float(r["end_s"])
            rows.append(r)
    return rows


def regime_day_lanes(rows=None):
    """What the chart draws: for each lane, a list of (start_hour, width_hours, key) pieces, where key is a category
    value or a status ("lab_excluded", "no_data")."""
    rows = load_regime_day() if rows is None else rows
    lanes = []
    for field, label in REGIME_DAY_SETTINGS["lanes"]:
        pieces = []
        for r in rows:
            key = r["status"] if r["status"] != "observed" else r[field]
            a, b = r["start_s"] / 3600.0, r["end_s"] / 3600.0
            if pieces and pieces[-1][2] == key and abs(pieces[-1][0] + pieces[-1][1] - a) < 1e-9:
                pieces[-1][1] += b - a
            else:
                pieces.append([a, b - a, key])
        lanes.append({"field": field, "label": label, "pieces": [tuple(p) for p in pieces]})
    return lanes


def regime_day_fingerprint(path=REGIME_DAY_DATA):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    h.update(json.dumps(REGIME_DAY_SETTINGS, sort_keys=True).encode("utf-8"))
    return REGIME_DAY_PREFIX + h.hexdigest()


def regime_day_png_matches(png_path=REGIME_DAY_OUT, data_path=REGIME_DAY_DATA):
    return png_text_chunks(png_path).get("Description") == regime_day_fingerprint(data_path)


def build_regime_day_figure(rows=None, data_path=REGIME_DAY_DATA):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    s = REGIME_DAY_SETTINGS
    rows = load_regime_day(data_path) if rows is None else rows
    lanes = regime_day_lanes(rows)
    fig, ax = plt.subplots(figsize=tuple(s["figsize"]), dpi=s["dpi"], facecolor=s["facecolor"])
    ax.set_facecolor(s["axes_facecolor"])
    n = len(lanes)
    used = set()
    for i, lane in enumerate(lanes):
        y = n - 1 - i
        cats = {c[0]: c for c in s["categories"][lane["field"]]}
        for a, w, key in lane["pieces"]:
            if key in s["status_styles"]:
                _, color, hatch = s["status_styles"][key]
                ax.broken_barh([(a, w)], (y + 0.1, 0.8), facecolors=color, hatch=hatch,
                               edgecolor=s["grid_color"], linewidth=0.4)
            else:
                color = cats[key][2] if key in cats else s["unknown_color"]
                ax.broken_barh([(a, w)], (y + 0.1, 0.8), facecolors=color, edgecolor=color, linewidth=0.4)
            used.add((lane["field"], key))
    ax.set_xlim(0, 24)
    ax.set_ylim(0, n)
    ax.set_xticks(list(range(0, 25, 2)))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)])
    ax.set_yticks([n - 1 - i + 0.5 for i in range(n)])
    ax.set_yticklabels([lane["label"] for lane in lanes])
    day = rows[0]["day"] if rows else ""
    title = s["title"] + (f" ({day})" if day else "")
    ax.set_title(title, color=s["text_color"], fontsize=12)
    ax.set_xlabel(s["xlabel"], color=s["text_color"])
    ax.tick_params(colors=s["text_color"])
    for spine in ax.spines.values():
        spine.set_color(s["text_color"])
    handles = []
    for field, _ in s["lanes"]:
        for key, label, color in s["categories"][field]:
            if (field, key) in used:
                handles.append(Patch(facecolor=color, edgecolor=s["grid_color"], label=label))
    for key, (label, color, hatch) in s["status_styles"].items():
        if any((f, key) in used for f, _ in s["lanes"]):
            handles.append(Patch(facecolor=color, edgecolor=s["grid_color"], hatch=hatch, label=label))
    leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=min(len(handles), 6),
                    frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(s["text_color"])
    if s["smoke_stamp"]:
        ax.text(0.5, 0.5, s["smoke_stamp"], transform=ax.transAxes, ha="center", va="center", fontsize=26,
                color="#cc3311", alpha=0.35, rotation=12)
    fig.text(0.5, 0.005, s["note"], ha="center", va="bottom", fontsize=7.5, color=s["text_color"])
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    return fig


def write_regime_day(path=REGIME_DAY_OUT, data_path=REGIME_DAY_DATA):
    fig = build_regime_day_figure(data_path=data_path)
    fig.savefig(path, format="png", facecolor=fig.get_facecolor(),
                metadata={"Software": None, "Description": regime_day_fingerprint(data_path)})
    return path



# ---------------------------------------------------------------------------------------------------------------
# Top chart (figures/top-decode-bars.png): paired bars, decode tokens/sec, mmap vs direct I/O, per memory limit.
# Drawn from figures/data/crossover.csv (columns mmap_d1_tps and direct_d1_tps). One panel per quant, because the
# same cgroup limit was measured in different sessions and quants, so limits are not pooled across quants.
#
#   python3 figures/make_figures.py                 also writes this chart (needs matplotlib)
#   python3 figures/make_figures.py --check         also verifies this chart's fingerprint (standard library only)
#
# Same fingerprint scheme as crossover.png: the only PNG text chunk is Description, with the prefix below and the
# SHA-256 of the CSV bytes followed by json.dumps([TOP_BARS_SETTINGS, [list(q) for q in QUANTS]], sort_keys=True).
# ---------------------------------------------------------------------------------------------------------------
TOP_BARS_OUT = os.path.join(HERE, "top-decode-bars.png")
TOP_BARS_PREFIX = "saint-inference-tuner top-decode-bars crossover.csv + settings sha256="

TOP_BARS_SETTINGS = {
    "title": "Memory-capped decode speed: mmap vs direct I/O, by memory limit",
    "xlabel": "Memory limit (cgroup limit, GiB), memory-capped runs",
    "ylabel": "Decode speed (tokens/sec)",
    "arms": [["mmap", "mmap (forced off)", "#8c959f"],
             ["direct", "direct I/O", "#0072B2"]],
    "figsize": [10.0, 4.6],
    "dpi": 150,
    "facecolor": "#ffffff",
    "axes_facecolor": "#ffffff",
    "text_color": "#1f2328",
    "grid_color": "#d0d7de",
    "bar_width": 0.38,
    "value_labels": True,
}


def top_bars_groups(rows=None):
    """One panel per quant, in QUANTS order: the rows of that quant sorted by cgroup limit, with the two arms'
    decode tokens/sec (mmap_d1_tps, direct_d1_tps). This is what the chart draws."""
    rows = load_rows() if rows is None else rows
    out = []
    for key, label, color, marker in QUANTS:
        pts = sorted((r for r in rows if r["quant"] == key), key=lambda r: r["cgroup_limit_gib"])
        out.append({
            "quant": key, "label": label,
            "limits": [r["cgroup_limit_gib"] for r in pts],
            "mmap": [r["mmap_d1_tps"] for r in pts],
            "direct": [r["direct_d1_tps"] for r in pts],
        })
    return out


def top_bars_fingerprint(path=DATA_FILE):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    h.update(json.dumps([TOP_BARS_SETTINGS, [list(q) for q in QUANTS]], sort_keys=True).encode("utf-8"))
    return TOP_BARS_PREFIX + h.hexdigest()


def top_bars_png_matches(png_path=TOP_BARS_OUT, data_path=DATA_FILE):
    return png_text_chunks(png_path).get("Description") == top_bars_fingerprint(data_path)


def _limit_label(v):
    return f"{v:g}"


def build_top_bars_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = TOP_BARS_SETTINGS
    groups = top_bars_groups()
    fig, axes = plt.subplots(1, len(groups), figsize=tuple(s["figsize"]), dpi=s["dpi"], facecolor=s["facecolor"],
                             sharey=True)
    ymax = max(max(g["mmap"] + g["direct"]) for g in groups) * 1.18
    width = s["bar_width"]
    handles = []
    seen = set()
    for ax, g in zip(axes, groups):
        ax.set_facecolor(s["axes_facecolor"])
        xs = list(range(len(g["limits"])))
        for j, (arm, label, color) in enumerate(s["arms"]):
            offset = (j - 0.5) * width
            bars = ax.bar([x + offset for x in xs], g[arm], width=width, color=color, label=label, zorder=3)
            if label not in seen:
                seen.add(label)
                handles.append(bars)
            if s["value_labels"]:
                for b, v in zip(bars, g[arm]):
                    ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.012, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=7.5, color=s["text_color"])
        ax.set_xticks(xs)
        ax.set_xticklabels([_limit_label(v) for v in g["limits"]])
        ax.set_title(g["label"], color=s["text_color"], fontsize=10)
        ax.set_ylim(0, ymax)
        ax.grid(True, axis="y", color=s["grid_color"], linewidth=0.8, zorder=0)
        ax.tick_params(colors=s["text_color"])
        for spine in ax.spines.values():
            spine.set_color(s["text_color"])
    axes[0].set_ylabel(s["ylabel"], color=s["text_color"])
    fig.supxlabel(s["xlabel"], color=s["text_color"], fontsize=9.5)
    fig.suptitle(s["title"], color=s["text_color"], fontsize=12)
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2, frameon=False)
    for t in leg.get_texts():
        t.set_color(s["text_color"])
    fig.tight_layout(rect=(0, 0.02, 1, 0.88))
    return fig


def write_top_bars(path=TOP_BARS_OUT):
    fig = build_top_bars_figure()
    fig.savefig(path, format="png", facecolor=fig.get_facecolor(),
                metadata={"Software": None, "Description": top_bars_fingerprint()})
    return path

if __name__ == "__main__":
    sys.exit(main())
