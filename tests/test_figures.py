"""Tests for the README figures: the data file, the chart settings, the committed images and the README alt text.

The package is standard library only, so everything here runs without matplotlib except the tests that draw the
chart (they skip when matplotlib is missing). The committed PNG carries a fingerprint of the data file and the chart
settings, so a stale image fails a standard-library test; pixels are never compared."""
import csv
import importlib.util
import os
import re
import shutil
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("make_figures", os.path.join(FIG, "make_figures.py"))
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)

try:
    import matplotlib
    import matplotlib.text
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

EM_DASH = "\u2014"


def read(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def luminance(hexcolor):
    r, g, b = (int(hexcolor[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


class DataTests(unittest.TestCase):
    def test_rows_are_the_published_points(self):
        rows = mf.load_rows()
        self.assertEqual(len(rows), 12)
        self.assertEqual([sum(r["quant"] == q for r in rows) for q in ("Q4_K_M", "Q6_K", "Q3_K_S")], [5, 4, 3])
        by = {(r["quant"], r["cgroup_limit_gib"]): r for r in rows}
        for key, ratio, pct, lo, hi in [(("Q4_K_M", 6.0), 2.84, 387.8, 384.0, 393.9), (("Q4_K_M", 9.0), 1.87, 304.6, 292.2, 309.9),
                                        (("Q6_K", 6.0), 3.86, 372.9, 370.9, 411.3), (("Q6_K", 10.0), 2.27, 255.4, 251.0, 257.2),
                                        (("Q3_K_S", 8.5), 1.40, 216.3, 200.7, 226.7), (("Q3_K_S", 8.0), 1.49, 253.4, 220.6, 700.0)]:
            r = by[key]
            self.assertEqual((r["logged_ratio"], r["d1_decode_pct"], r["d1_ci_low"], r["d1_ci_high"]), (ratio, pct, lo, hi))

    def test_rows_are_self_consistent(self):
        for r in mf.load_rows():
            self.assertLessEqual(r["d1_ci_low"], r["d1_decode_pct"]); self.assertLessEqual(r["d1_decode_pct"], r["d1_ci_high"])
            self.assertLessEqual(r["d2_ci_low"], r["d2_decode_pct"]); self.assertLessEqual(r["d2_decode_pct"], r["d2_ci_high"])
            self.assertEqual(r["direct_faster_pairs"], r["pairs"])
            self.assertGreater(r["d1_ci_low"], 0)
            # the published throughput pair agrees with the published percentage to rounding
            implied = (r["direct_d1_tps"] / r["mmap_d1_tps"] - 1) * 100
            self.assertAlmostEqual(implied, r["d1_decode_pct"], delta=max(8.0, r["d1_decode_pct"] * 0.05))

    def test_data_file_has_no_paths_or_dashes(self):
        for name in (os.path.join("data", "crossover.csv"), os.path.join("data", "SOURCE.txt")):
            text = read(os.path.join(FIG, name))
            self.assertNotIn(EM_DASH, text)
            self.assertNotRegex(text, r"/home/|/Users/|C:\\")

    def test_series_match_the_data_file(self):
        with open(os.path.join(FIG, "data", "crossover.csv"), newline="") as f:
            raw = list(csv.DictReader(f))
        series = mf.crossover_series()
        self.assertEqual([s["quant"] for s in series], ["Q4_K_M", "Q6_K", "Q3_K_S"])
        for s in series:
            pts = sorted((r for r in raw if r["quant"] == s["quant"]), key=lambda r: float(r["logged_ratio"]))
            self.assertEqual(s["x"], [float(r["logged_ratio"]) for r in pts])
            self.assertEqual(s["y"], [float(r["d1_decode_pct"]) for r in pts])
            for i, r in enumerate(pts):
                self.assertAlmostEqual(s["y"][i] - s["err_low"][i], float(r["d1_ci_low"]), places=6)
                self.assertAlmostEqual(s["y"][i] + s["err_high"][i], float(r["d1_ci_high"]), places=6)
        self.assertEqual(sum(len(s["x"]) for s in series), len(raw))


class SettingsTests(unittest.TestCase):
    def test_light_solid_background(self):
        for k in ("facecolor", "axes_facecolor"):
            self.assertRegex(mf.SETTINGS[k], r"^#[0-9a-f]{6}$")
            self.assertGreater(luminance(mf.SETTINGS[k]), 0.9)
        self.assertLess(luminance(mf.SETTINGS["text_color"]), 0.3)

    def test_no_curve_is_drawn_through_separate_sessions(self):
        self.assertEqual(mf.SETTINGS["linestyle"], "none")

    def test_annotation_is_the_requested_wording_and_points_at_the_wide_interval(self):
        ann = mf.SETTINGS["annotation"]
        self.assertEqual(ann["text"], "wide interval from one run;\ndisclosed in the linked comment")
        self.assertEqual(ann["row"], {"quant": "Q3_K_S", "cgroup_limit_gib": 8.0})
        self.assertEqual(mf.annotation_target(), (1.49, 700.0))
        self.assertNotIn(EM_DASH, ann["text"])

    def test_labels_have_no_em_dash_and_axes_are_as_requested(self):
        texts = [mf.SETTINGS[k] for k in ("title", "xlabel", "ylabel", "note")] + [q[1] for q in mf.QUANTS] + [mf.SETTINGS["annotation"]["text"]]
        for t in texts:
            self.assertNotIn(EM_DASH, t)
        self.assertEqual(mf.SETTINGS["xlabel"], "Expert-to-memory ratio (higher means tighter memory)")
        self.assertNotIn("logged", mf.SETTINGS["xlabel"])
        self.assertIn("speedup", mf.SETTINGS["ylabel"])
        self.assertEqual(len(mf.QUANTS), 3)


class PngTests(unittest.TestCase):
    PNG = os.path.join(FIG, "crossover.png")

    def test_committed_png_was_made_from_current_data_and_settings(self):
        self.assertTrue(os.path.exists(self.PNG))
        self.assertTrue(mf.png_matches_data(self.PNG))

    def test_fingerprint_covers_the_annotation_text(self):
        before = mf.fingerprint()
        ann = dict(mf.SETTINGS["annotation"], text="changed")
        old = mf.SETTINGS["annotation"]
        mf.SETTINGS["annotation"] = ann
        try:
            self.assertNotEqual(mf.fingerprint(), before)
        finally:
            mf.SETTINGS["annotation"] = old
        self.assertEqual(mf.fingerprint(), before)

    def test_fingerprint_changes_with_the_data(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "crossover.csv")
            shutil.copy(os.path.join(FIG, "data", "crossover.csv"), p)
            self.assertEqual(mf.fingerprint(p), mf.fingerprint())
            with open(p, "a") as f:
                f.write("Q4_K_M,x,5,1.0,1,1.0,1.0,1.0,1,1.0,1.0,1.0,1.0,1.0,1.0\n")
            self.assertNotEqual(mf.fingerprint(p), mf.fingerprint())

    def test_png_metadata_is_only_the_fingerprint(self):
        self.assertEqual(set(mf.png_text_chunks(self.PNG)), {"Description"})
        self.assertNotIn("Software", mf.png_text_chunks(self.PNG))
        with open(self.PNG, "rb") as f:
            blob = f.read()
        self.assertNotRegex(blob.decode("latin-1"), r"/home/|/Users/|matplotlib|Software")

    def test_png_size_matches_settings(self):
        with open(self.PNG, "rb") as f:
            head = f.read(24)
        w, h = struct.unpack(">II", head[16:24])
        fw, fh = mf.SETTINGS["figsize"]
        self.assertEqual((w, h), (int(fw * mf.SETTINGS["dpi"]), int(fh * mf.SETTINGS["dpi"])))


@unittest.skipUnless(HAVE_MPL, "matplotlib is not installed (optional figures extra)")
class DrawnChartTests(unittest.TestCase):
    def test_axes_hold_exactly_the_series_and_settings(self):
        fig = mf.build_crossover_figure()
        ax = fig.axes[0]
        s = mf.SETTINGS
        self.assertEqual((ax.get_title(), ax.get_xlabel(), ax.get_ylabel()), (s["title"], s["xlabel"], s["ylabel"]))
        self.assertEqual(ax.get_xlim(), tuple(s["xlim"])); self.assertEqual(ax.get_ylim(), tuple(s["ylim"]))
        self.assertEqual(fig.get_facecolor()[:3], (1.0, 1.0, 1.0))
        series = mf.crossover_series()
        self.assertEqual(len(ax.containers), len(series))
        for cont, ser in zip(ax.containers, series):
            self.assertEqual(cont.get_label(), ser["label"])
            self.assertEqual(list(cont.lines[0].get_xdata()), ser["x"])
            self.assertEqual(list(cont.lines[0].get_ydata()), ser["y"])
            self.assertEqual(cont.lines[0].get_linestyle(), "None")
        self.assertEqual([t.get_text() for t in ax.get_legend().get_texts()], [q["label"] for q in series])

    def test_annotation_is_drawn_on_the_top_of_the_wide_error_bar(self):
        fig = mf.build_crossover_figure()
        ax = fig.axes[0]
        anns = [t for t in ax.texts if isinstance(t, matplotlib.text.Annotation)]
        self.assertEqual(len(anns), 1)
        self.assertEqual(anns[0].get_text(), mf.SETTINGS["annotation"]["text"])
        self.assertEqual(tuple(anns[0].xy), mf.annotation_target())
        self.assertEqual(tuple(anns[0].xy), (1.49, 700.0))

    def test_written_png_carries_the_fingerprint_and_no_software_chunk(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "out.png")
            mf.write_crossover(p)
            self.assertEqual(mf.png_text_chunks(p), {"Description": mf.fingerprint()})
            self.assertTrue(mf.png_matches_data(p))


class SvgAndReadmeTests(unittest.TestCase):
    SVG = os.path.join(FIG, "architecture.svg")

    def test_svg_is_valid_light_and_clean(self):
        text = read(self.SVG)
        root = ET.fromstring(text)
        ns = "{http://www.w3.org/2000/svg}"
        self.assertEqual(root.tag, ns + "svg")
        self.assertTrue(root.find(ns + "title").text.strip())
        self.assertTrue(root.find(ns + "desc").text.strip())
        first = root.find(ns + "rect")
        self.assertEqual(first.get("width"), "960"); self.assertEqual(first.get("fill"), "#ffffff")
        self.assertNotIn("<!--", text)
        self.assertNotIn(EM_DASH, text)
        self.assertNotRegex(text, r"/home/|/Users/|C:\\|\.local|~/")

    def test_svg_has_the_three_layers_and_outputs(self):
        words = " ".join(t.text or "" for t in ET.fromstring(read(self.SVG)).iter("{http://www.w3.org/2000/svg}text"))
        for w in ("Engines", "llama.cpp llama-server", "llama.cpp-family servers", "engine-neutral core", "Adapters",
                  "classification", "Profiles", "Reports", "OS telemetry", "/proc and /sys", "cgroup and PSI", "nvidia-smi",
                  "127.0.0.1", "data/", "reports/"):
            self.assertIn(w, words)

    def test_every_readme_figure_has_alt_text(self):
        readme = read(os.path.join(ROOT, "README.md"))
        figs = re.findall(r"!\[([^\]]*)\]\((figures/[^)]+)\)", readme)
        self.assertEqual(sorted(p for _, p in figs), ["figures/architecture.svg", "figures/crossover.png", "figures/top-decode-bars.png"])
        for alt, path in figs:
            self.assertGreater(len(alt), 40, path)
            self.assertNotIn(EM_DASH, alt)
            self.assertTrue(os.path.exists(os.path.join(ROOT, path)))
        self.assertIn("Measured on the project's machine; details in the", readme)
        self.assertIn("https://github.com/ggml-org/llama.cpp/pull/33698#issuecomment-", readme)

    def test_makefile_has_figures_targets(self):
        mk = read(os.path.join(ROOT, "Makefile"))
        for target in ("figures:", "figures-check:", "test:"):
            self.assertIn(target, mk)
        self.assertNotIn(EM_DASH, mk)


class TopBarsTests(unittest.TestCase):
    PNG = os.path.join(FIG, "top-decode-bars.png")
    CAPTION = ("Decode speed on the author's machine under memory limits, direct I/O vs mmap forced off. Saint checks "
               "whether your engine's log shows the measured regime and, with your approval, applies it and checks that "
               "output is unchanged.")

    def test_groups_are_the_csv_decode_rates(self):
        with open(os.path.join(FIG, "data", "crossover.csv"), newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        groups = mf.top_bars_groups()
        self.assertEqual([g["quant"] for g in groups], [q[0] for q in mf.QUANTS])
        for g in groups:
            want = sorted((r for r in rows if r["quant"] == g["quant"]), key=lambda r: float(r["cgroup_limit_gib"]))
            self.assertEqual(g["limits"], [float(r["cgroup_limit_gib"]) for r in want])
            self.assertEqual(g["mmap"], [float(r["mmap_d1_tps"]) for r in want])
            self.assertEqual(g["direct"], [float(r["direct_d1_tps"]) for r in want])
        self.assertEqual(sum(len(g["limits"]) for g in groups), 12)

    def test_direct_io_bar_is_higher_than_mmap_in_every_pair(self):
        for g in mf.top_bars_groups():
            for m, d in zip(g["mmap"], g["direct"]):
                self.assertGreater(d, m)

    def test_memory_capped_framing_is_on_the_chart(self):
        s = mf.TOP_BARS_SETTINGS
        self.assertIn("Memory-capped", s["title"])
        self.assertIn("memory-capped", s["xlabel"])
        self.assertIn("tokens/sec", s["ylabel"])
        self.assertEqual([a[0] for a in s["arms"]], ["mmap", "direct"])
        self.assertEqual([a[1] for a in s["arms"]], ["mmap (forced off)", "direct I/O"])   # the bundle's mmap arm set =0
        self.assertNotIn("default", s["arms"][0][1])
        for t in (s["title"], s["xlabel"], s["ylabel"]) + tuple(a[1] for a in s["arms"]):
            self.assertNotIn(EM_DASH, t)
            self.assertNotIn("\u2013", t)

    def test_committed_png_was_made_from_current_data_and_settings(self):
        self.assertTrue(os.path.exists(self.PNG))
        self.assertTrue(mf.top_bars_png_matches(self.PNG))
        self.assertEqual(mf.png_text_chunks(self.PNG).keys(), {"Description"})

    def test_fingerprint_changes_with_the_settings(self):
        before = mf.top_bars_fingerprint()
        old = mf.TOP_BARS_SETTINGS["title"]
        mf.TOP_BARS_SETTINGS["title"] = old + " changed"
        try:
            self.assertNotEqual(mf.top_bars_fingerprint(), before)
        finally:
            mf.TOP_BARS_SETTINGS["title"] = old
        self.assertEqual(mf.top_bars_fingerprint(), before)

    def test_readme_places_the_chart_under_the_claim_with_the_caption_and_alt_text(self):
        lines = read(os.path.join(ROOT, "README.md")).split("\n")
        self.assertTrue(lines[6].startswith('To our knowledge, Saint is the first tool to do each of these for local AI:'))
        image = [i for i, ln in enumerate(lines) if "](figures/top-decode-bars.png)" in ln]
        self.assertEqual(len(image), 1)
        i = image[0]
        self.assertGreater(i, 6)
        self.assertLess(i, lines.index("## Quickstart"))
        status = [j for j, ln in enumerate(lines) if ln.startswith("**Status:** ")]
        self.assertEqual(len(status), 1)
        self.assertLess(i, status[0])
        alt = re.match(r"!\[([^\]]*)\]\(figures/top-decode-bars.png\)", lines[i]).group(1)
        self.assertGreater(len(alt), 40)
        self.assertIn("memory-capped", alt)
        self.assertIn("mmap", alt)
        self.assertIn("direct I/O", alt)
        caption = next(ln for ln in lines[i + 1:i + 4] if ln.strip())
        self.assertEqual(caption, "*" + self.CAPTION + "*")
        self.assertIn("memory limits", caption)                 # memory-capped bound
        for part in ("your engine's log", "with your approval", "checks that output is unchanged"):
            self.assertIn(part, caption)                        # the three parts that must survive any trimming
        self.assertNotIn("your machine", caption)
        self.assertNotIn("finds the " + "machines", caption)
        self.assertIn("forced off", alt)


if __name__ == "__main__":
    unittest.main()
