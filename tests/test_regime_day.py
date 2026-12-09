"""Tests for the regime-day figure pipeline: observer JSONL -> sanitized CSV -> figures/regime-day.png.

Standard library only, except the tests that draw the chart (skipped without matplotlib). Synthetic observer
records only. The plotted data and chart settings are compared; pixels are never compared."""
import csv
import datetime
import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
sys.dont_write_bytecode = True


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(FIG, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mf = _load("make_figures")
ex = _load("extract_regime_day")

try:
    import matplotlib  # noqa: F401
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

EM_DASH = "\u2014"


def ts(day, h, m, s=0):
    return datetime.datetime(day.year, day.month, day.day, h, m, s).timestamp()


def regime(t, machine_use="idle", zram="green", lab=0, engine_up=False, session_source="none"):
    return {"type": "regime", "machine_use": machine_use, "zram": zram, "session_source": session_source,
            "lab": lab, "engine_up": engine_up, "contaminated": False, "t": t, "schema": 1}


def note(t, msg):
    return {"type": "note", "msg": msg, "t": t, "schema": 1}


def write_jsonl(path, recs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)


def full_day_records(day, lab_hour=None):
    """Observer start at 00:00, a regime record every 60 s through 23:59, stop at 23:59:30."""
    recs = [note(ts(day, 0, 0, 0), "observer start")]
    t = ts(day, 0, 1, 0)
    end = ts(day, 23, 59, 30)
    while t <= end:
        h = datetime.datetime.fromtimestamp(t).hour
        lab = 1 if (lab_hour is not None and h == lab_hour) else 0
        mu = "inference" if 9 <= h < 12 else "idle"
        recs.append(regime(t, machine_use=mu, lab=lab, engine_up=(9 <= h < 12)))
        t += 60.3
    recs.append(note(end + 1, "observer stop"))
    return recs


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def segments(self, recs, day):
        p = os.path.join(self.d, "data", f"observer-{day.isoformat()}.jsonl")
        write_jsonl(p, recs)
        regimes, stops, starts, bad = ex.read_events(ex.find_inputs([self.d]))
        self.assertEqual(bad, 0)
        return ex.day_segments(ex.windows(regimes, stops, starts), day)

    def test_windows_tile_a_run_without_slivers(self):
        day = datetime.date(2026, 12, 10)
        segs = self.segments(full_day_records(day), day)
        self.assertEqual([s["status"] for s in segs], ["observed", "observed", "observed", "no_data"])
        self.assertEqual([s["machine_use"] for s in segs[:3]], ["idle", "inference", "idle"])
        self.assertAlmostEqual(segs[0]["start_s"], 0.0, places=3)
        self.assertAlmostEqual(segs[1]["start_s"], 9 * 3600, delta=61)
        self.assertAlmostEqual(segs[2]["start_s"], 12 * 3600, delta=61)

    def test_lab_window_excludes_its_whole_hour(self):
        day = datetime.date(2026, 12, 10)
        segs = self.segments(full_day_records(day, lab_hour=14), day)
        lab = [s for s in segs if s["status"] == "lab_excluded"]
        self.assertEqual(len(lab), 1)
        self.assertEqual((lab[0]["start_s"], lab[0]["end_s"]), (14 * 3600.0, 15 * 3600.0))
        self.assertEqual(lab[0]["machine_use"], "")

    def test_gap_between_runs_is_no_data_and_window_does_not_start_before_observer_start(self):
        day = datetime.date(2026, 12, 10)
        recs = [note(ts(day, 1, 0), "observer start"), regime(ts(day, 1, 0, 30)), regime(ts(day, 1, 1, 30)),
                note(ts(day, 1, 1, 40), "observer stop"),
                note(ts(day, 3, 0), "observer start"), regime(ts(day, 3, 0)), regime(ts(day, 3, 1))]
        segs = self.segments(recs, day)
        kinds = [(s["status"], ex.clock(s["start_s"]), ex.clock(s["end_s"])) for s in segs]
        self.assertEqual(kinds, [("no_data", "00:00:00", "01:00:00"), ("observed", "01:00:00", "01:01:30"),
                                 ("no_data", "01:01:30", "03:00:00"), ("observed", "03:00:00", "03:01:00"),
                                 ("no_data", "03:01:00", "24:00:00")])

    def test_csv_is_sanitized(self):
        day = datetime.date(2026, 12, 10)
        p = os.path.join(self.d, "observer-x.jsonl")
        write_jsonl(p, full_day_records(day))
        out = os.path.join(self.d, "regime-day.csv")
        for d in (datetime.date(2026, 12, 9), datetime.date(2026, 12, 11)):
            write_jsonl(os.path.join(self.d, f"observer-{d.isoformat()}.jsonl"), full_day_records(d))
        self.assertEqual(ex.main(["--observer-dir", self.d, "--day", day.isoformat(), "--out", out]), 0)
        with open(out, encoding="utf-8") as f:
            text = f.read()
        self.assertEqual(text.splitlines()[0].split(","), ex.FIELDS)
        self.assertNotIn(EM_DASH, text)
        self.assertNotRegex(text, r"/home/|/Users/|~/|pid|host")
        rows = list(csv.DictReader(text.splitlines()))
        self.assertEqual(rows[0]["start_s"], "0.0")
        self.assertEqual(rows[-1]["end_s"], "86400.0")


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def add_day(self, day, recs=None):
        write_jsonl(os.path.join(self.d, f"observer-{day.isoformat()}.jsonl"), recs or full_day_records(day))

    def run_extract(self, day, *extra):
        os.makedirs(os.path.join(self.d, "out"), exist_ok=True)
        out = os.path.join(self.d, "out", "regime-day.csv")
        return ex.main(["--observer-dir", self.d, "--day", day.isoformat(), "--out", out] + list(extra)), out

    def test_dec_8_is_never_a_candidate_but_smoke_is_allowed_and_marked(self):
        day = datetime.date(2026, 12, 8)
        self.add_day(day)
        rc, out = self.run_extract(day)
        self.assertEqual(rc, 3)
        self.assertFalse(os.path.exists(out))
        rc, out = self.run_extract(day, "--smoke")
        self.assertEqual(rc, 0)
        smoke = os.path.join(self.d, "out", "SMOKE-regime-day.csv")
        self.assertTrue(os.path.exists(smoke))
        with open(os.path.splitext(smoke)[0] + ".coverage.json") as f:
            cov = json.load(f)
        self.assertTrue(cov["smoke"])
        self.assertFalse(cov["candidate"])

    def test_needs_three_candidate_days(self):
        days = [datetime.date(2026, 12, 9), datetime.date(2026, 12, 10)]
        for d in days:
            self.add_day(d)
        rc, _ = self.run_extract(days[1])
        self.assertEqual(rc, 3)
        self.add_day(datetime.date(2026, 12, 11))
        rc, out = self.run_extract(days[1])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.exists(out))

    def test_partial_day_is_not_a_candidate(self):
        for d in (datetime.date(2026, 12, 9), datetime.date(2026, 12, 10)):
            self.add_day(d)
        partial = datetime.date(2026, 12, 11)
        self.add_day(partial, [note(ts(partial, 8, 0), "observer start"), regime(ts(partial, 8, 0)),
                               regime(ts(partial, 8, 1)), regime(ts(partial, 20, 0))])
        rc, _ = self.run_extract(partial)
        self.assertEqual(rc, 3)


class FigureTests(unittest.TestCase):
    ROWS_CSV = ("day,start_s,end_s,start_clock,end_clock,status,machine_use,zram,session_source,engine_up\n"
                "2026-12-10,0.0,3600.0,00:00:00,01:00:00,no_data,,,,\n"
                "2026-12-10,3600.0,7200.0,01:00:00,02:00:00,observed,idle,green,none,0\n"
                "2026-12-10,7200.0,10800.0,02:00:00,03:00:00,lab_excluded,,,,\n"
                "2026-12-10,10800.0,86400.0,03:00:00,24:00:00,observed,inference,amber,chat,1\n")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.csv = os.path.join(self.tmp.name, "regime-day.csv")
        with open(self.csv, "w", encoding="utf-8") as f:
            f.write(self.ROWS_CSV)

    def test_lanes_match_the_csv(self):
        lanes = mf.regime_day_lanes(mf.load_regime_day(self.csv))
        self.assertEqual([l["field"] for l in lanes], ["machine_use", "zram", "engine_up"])
        self.assertEqual(lanes[0]["pieces"], [(0.0, 1.0, "no_data"), (1.0, 1.0, "idle"), (2.0, 1.0, "lab_excluded"),
                                              (3.0, 21.0, "inference")])
        self.assertEqual([p[2] for p in lanes[1]["pieces"]], ["no_data", "green", "lab_excluded", "amber"])
        self.assertEqual([p[2] for p in lanes[2]["pieces"]], ["no_data", "0", "lab_excluded", "1"])

    def test_light_background_and_no_em_dash_in_settings(self):
        s = mf.REGIME_DAY_SETTINGS
        for k in ("facecolor", "axes_facecolor"):
            r, g, b = (int(s[k][i:i + 2], 16) / 255 for i in (1, 3, 5))
            self.assertGreater(0.2126 * r + 0.7152 * g + 0.0722 * b, 0.9)
        self.assertEqual(s["dpi"], 150)
        self.assertEqual(s["smoke_stamp"], "")
        blob = json.dumps(s)
        self.assertNotIn(EM_DASH, blob)
        self.assertNotRegex(blob, r"/home/|/Users/")

    def test_fingerprint_changes_with_data_and_settings(self):
        before = mf.regime_day_fingerprint(self.csv)
        with open(self.csv, "a") as f:
            f.write("2026-12-10,0,0,00:00:00,00:00:00,no_data,,,,\n")
        self.assertNotEqual(mf.regime_day_fingerprint(self.csv), before)

    def test_crossover_fingerprint_is_unchanged_by_the_regime_day_settings(self):
        before = mf.fingerprint()
        old = mf.REGIME_DAY_SETTINGS["title"]
        mf.REGIME_DAY_SETTINGS["title"] = "changed"
        try:
            self.assertEqual(mf.fingerprint(), before)
        finally:
            mf.REGIME_DAY_SETTINGS["title"] = old

    def test_makefile_has_regime_day_targets(self):
        with open(os.path.join(ROOT, "Makefile"), encoding="utf-8") as f:
            mk = f.read()
        for t in ("regime-day:", "regime-day-check:"):
            self.assertIn(t, mk)

    @unittest.skipUnless(HAVE_MPL, "matplotlib is not installed (optional figures extra)")
    def test_written_png_carries_only_the_fingerprint_at_150_dpi(self):
        png = os.path.join(self.tmp.name, "regime-day.png")
        mf.write_regime_day(png, self.csv)
        self.assertEqual(mf.png_text_chunks(png), {"Description": mf.regime_day_fingerprint(self.csv)})
        self.assertTrue(mf.regime_day_png_matches(png, self.csv))
        with open(png, "rb") as f:
            blob = f.read()
        w, h = struct.unpack(">II", blob[16:24])
        fw, fh = mf.REGIME_DAY_SETTINGS["figsize"]
        self.assertEqual((w, h), (int(fw * 150), int(fh * 150)))
        self.assertNotRegex(blob.decode("latin-1"), r"/home/|/Users/|matplotlib|Software")

    @unittest.skipUnless(HAVE_MPL, "matplotlib is not installed (optional figures extra)")
    def test_drawn_lanes_hold_the_pieces(self):
        fig = mf.build_regime_day_figure(data_path=self.csv)
        ax = fig.axes[0]
        self.assertEqual(ax.get_xlim(), (0.0, 24.0))
        self.assertEqual(fig.get_facecolor()[:3], (1.0, 1.0, 1.0))
        self.assertIn("2026-12-10", ax.get_title())


if __name__ == "__main__":
    unittest.main()
