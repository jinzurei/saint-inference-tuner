"""Tests for saint_observer.basalt_sweep: reading a finished Basalt knob
sweep folder and building the verified findings rows.

Every test builds a synthetic sweep folder (launch log, cmds folder,
per-config svgjs.log / runs.jsonl / server.log / conc.jsonl) in a
throwaway directory; nothing real is read and nothing is deleted.
"""
import json
import os
import sys
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import basalt_sweep as bs
from saint_observer import basalt_tune as bt
from saint_observer import update2_findings as uf

BASE_ARGV = ("--kv int8 --max-context 8192 --ple-io direct "
             "--stall-seconds 300 --vram-reserve-mib 256 "
             "--ram-reserve-mib 512").split()


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def _run(rep, md5, tps, wall=4.0, acc=76, n=1024):
    return {"wall_s": wall, "finish": "length",
            "text_md5": md5, "decode_n": n, "decode_tps": tps,
            "acc_pct": acc, "id": "svgjs", "rep": rep}


def _cfg(root, label, md5s, tpss, wall=4.0, acc=76, echo=None,
         extra_summary=None):
    cfg = os.path.join(root, label)
    runs = [{"wall_s": 1.0, "warmup": True, "text_md5": "warmupmd5",
             "decode_n": 32, "decode_tps": 42.5}]
    for i, (md5, tps) in enumerate(zip(md5s, tpss)):
        runs.append(_run(i, md5, tps, wall=wall, acc=acc))
    _write(os.path.join(cfg, "svgjs", "runs.jsonl"),
           "".join(json.dumps(r) + "\n" for r in runs))
    summary = {"decode_tps_median": sorted(tpss)[len(tpss) // 2],
               "decode_tps_max": max(tpss),
               "acc_pct_median": acc,
               "identical_across_reps": len(set(md5s)) == 1}
    if extra_summary:
        summary.update(extra_summary)
    lines = ["rep%d svgjs pp None decode %.1f n=1024 acc=%d dl=4.8"
             % (i, t, acc) for i, t in enumerate(tpss)]
    lines.append(json.dumps(summary))
    _write(os.path.join(cfg, "svgjs.log"), "\n".join(lines) + "\n")
    if echo is not None:
        _write(os.path.join(cfg, "server.log"), echo)
    return cfg


def _echo(kv="int8", ctx=8192, reserve=256, rres=512, spec=8):
    return ("[server] legend   pp=prompt read\n"
            "[server] Qwen4-35B-A3B  kv=%s ctx=%d ple-io=direct "
            "stall-seconds=300 reserve=%dMiB ram-reserve=%dMiB spec=%d "
            "temp=1.0\n" % (kv, ctx, reserve, rres, spec))


def _sweep(tmp, tag="s9"):
    """A small synthetic sweep: two NVFP4 baselines (stable md5 A, and
    one whose reps disagree), one faster lossless candidate, one slower
    candidate, one clamped candidate, one that failed to load, and one
    STQ baseline with a faster candidate."""
    root = os.path.join(tmp, "sweep")
    os.makedirs(root)
    cmds = []
    launch = []

    def add(label, argv, loaded=True, peaks=True):
        cmds.append((label, argv))
        if loaded:
            launch.append("%s unit p32s9-1-1 pid 100: %s"
                          % (label, " ".join(argv)))
            launch.append("%s loaded in 42s vram 15000 cg 12000" % label)
            launch.append("%s svg exit 0 {}" % label)
            if peaks:
                launch.append("%s vram_peak 15100 gpu_util_avg_when_busy "
                              "80 cgpeak 13000 swappeak 0 oomkill "
                              "oom_kill 0 now" % label)
        else:
            launch.append("%s unit p32s9-2-2 pid 101: %s"
                          % (label, " ".join(argv)))
            launch.append("%s FAILED to load someday cgpeak 9000 "
                          "error: out of memory" % label)

    add("D0-nvfp4-base", BASE_ARGV)
    _cfg(root, "D0-nvfp4-base", ["aaa", "aaa", "aaa"], [200.0, 202.0, 201.0],
         echo=_echo())
    add("E0-nvfp4-base-b", BASE_ARGV)
    _cfg(root, "E0-nvfp4-base-b", ["aaa", "aaa", "aaa"], [203.0, 204.0, 205.0],
         echo=_echo())
    add("D1-nvfp4-spec12", BASE_ARGV + ["--spec", "12"])
    _cfg(root, "D1-nvfp4-spec12", ["aaa", "aaa", "aaa"], [240.0, 242.0, 241.0],
         wall=4.2, acc=80, echo=_echo(spec=12))
    add("D2-nvfp4-slower", BASE_ARGV + ["--spec", "4"])
    _cfg(root, "D2-nvfp4-slower", ["bbb", "bbb", "bbb"], [150.0, 151.0, 149.0],
         echo=_echo(spec=4))
    add("V1-nvfp4-vres0", ["--kv", "int8", "--max-context", "8192",
                           "--ple-io", "direct", "--stall-seconds", "300",
                           "--vram-reserve-mib", "0",
                           "--ram-reserve-mib", "512"])
    _cfg(root, "V1-nvfp4-vres0", ["aaa", "aaa", "aaa"], [205.0, 206.0, 204.0],
         echo=_echo(reserve=128))
    add("X1-nvfp4-broken", BASE_ARGV + ["--spec", "16"], loaded=False,
        peaks=False)
    add("U0-stq275-base", BASE_ARGV + ["--spec", "12"])
    _cfg(root, "U0-stq275-base", ["ccc", "ccc", "ccc"], [320.0, 321.0, 322.0],
         echo=_echo(spec=12))
    add("U1-stq275-spec16", BASE_ARGV + ["--spec", "16"])
    _cfg(root, "U1-stq275-spec16", ["ccc", "ccc", "ccc"], [360.0, 361.0, 362.0],
         echo=_echo(spec=16))

    for label, argv in cmds:
        _write(os.path.join(root, "cmds-%s" % tag, label),
               "\n".join(argv) + "\n")
    _write(os.path.join(root, "launch-%s.log" % tag), "\n".join(launch) + "\n")
    return root


class TestPackOf(unittest.TestCase):
    def test_stq_wins_over_a_kv_mention(self):
        self.assertEqual(bs.pack_of("S1-stq275-kvnvfp4"), "stq")
        self.assertEqual(bs.pack_of("D0-nvfp4-base"), "nvfp4")
        self.assertEqual(bs.pack_of("U0-stq275-spec12-base-b"), "stq")
        self.assertEqual(bs.pack_of("mystery"), "unknown")


class TestParseLaunchLog(unittest.TestCase):
    def test_parses_loads_failures_and_peaks(self):
        text = ("\n".join([
            "D0-nvfp4-base unit p32s3-1-9 pid 42: --kv int8 --spec 8",
            "D0-nvfp4-base loaded in 42s vram 15000 cg 12000",
            "D0-nvfp4-base svg exit 0 {}",
            "D0-nvfp4-base vram_peak 15100 gpu_util_avg_when_busy 80 "
            "cgpeak 13000 swappeak 0 oomkill oom_kill 0 someday",
            "X1-nvfp4-broken unit p32s3-2-9 pid 43: --spec 16",
            "X1-nvfp4-broken FAILED to load someday cgpeak 9000 error: "
            "out of memory",
        ]))
        got = bs.parse_launch_log(text)
        self.assertEqual(set(got), {"D0-nvfp4-base", "X1-nvfp4-broken"})
        d0 = got["D0-nvfp4-base"]
        self.assertTrue(d0["loaded"])
        self.assertFalse(d0["failed"])
        self.assertEqual(d0["argv"], ["--kv", "int8", "--spec", "8"])
        self.assertEqual(d0["svg_exit"], 0)
        self.assertEqual(d0["oom_kills"], 0)
        self.assertEqual(d0["vram_peak_mib"], 15100)
        x1 = got["X1-nvfp4-broken"]
        self.assertFalse(x1["loaded"])
        self.assertTrue(x1["failed"])
        self.assertIn("out of memory", x1["fail_note"])

    def test_empty_log(self):
        self.assertEqual(bs.parse_launch_log(""), {})


class TestClampDetection(unittest.TestCase):
    def test_requested_zero_effective_floor_is_marked(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "V1-nvfp4-vres0")
            _write(os.path.join(cfg, "server.log"), _echo(reserve=128))
            argv = ["--kv", "int8", "--vram-reserve-mib", "0"]
            got = bs.detect_clamps(cfg, argv)
            self.assertEqual(len(got), 1)
            self.assertIn("vram-reserve-mib", got[0])
            self.assertIn("requested 0", got[0])
            self.assertIn("128", got[0])

    def test_matching_echo_is_not_marked(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "D0-nvfp4-base")
            _write(os.path.join(cfg, "server.log"), _echo())
            self.assertEqual(bs.detect_clamps(cfg, list(BASE_ARGV)), [])

    def test_missing_server_log_is_not_marked(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "D0-nvfp4-base")
            os.makedirs(cfg)
            self.assertEqual(bs.detect_clamps(cfg, list(BASE_ARGV)), [])


class TestKnobChanges(unittest.TestCase):
    def test_diff_against_baseline_argv(self):
        cand = list(BASE_ARGV) + ["--spec", "12", "--drafter", "dflash2"]
        got = bs.knob_changes(cand, list(BASE_ARGV))
        self.assertEqual(set(got), {"spec", "drafter"})
        self.assertEqual(got["spec"]["value"], "12")
        self.assertIsNone(got["spec"]["baseline"])
        self.assertEqual(got["drafter"]["value"], "dflash2")

    def test_changed_value_shows_baseline(self):
        base = list(BASE_ARGV)
        cand = list(base)
        idx = cand.index("--ram-reserve-mib")
        cand[idx + 1] = "1024"
        got = bs.knob_changes(cand, base)
        self.assertEqual(got["ram-reserve-mib"]["value"], "1024")
        self.assertEqual(got["ram-reserve-mib"]["baseline"], "512")

    def test_identical_argv_is_empty(self):
        self.assertEqual(bs.knob_changes(list(BASE_ARGV), list(BASE_ARGV)),
                         {})


class TestBuildFindings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = _sweep(self.tmp.name)
        self.records = bs.parse_sweep(self.root, "s9")
        self.rows = bs.build_findings(self.records)

    def _row(self, prefix):
        for row in self.rows:
            if row["config"].startswith(prefix):
                return row
        self.fail("no row for " + prefix)

    def test_every_config_is_a_row(self):
        self.assertEqual(len(self.rows), 8)

    def test_baseline_rows_are_reference(self):
        d0 = self._row("D0")
        self.assertTrue(d0["baseline"])
        self.assertEqual(d0["label"], "baseline")
        self.assertFalse(d0["recommended"])

    def test_faster_identical_candidate_is_lossless_and_recommended(self):
        d1 = self._row("D1")
        self.assertFalse(d1["baseline"])
        self.assertEqual(d1["label"], bt.LOSSLESS)
        self.assertEqual(d1["decode_tps_median"], 241.0)
        self.assertEqual(d1["decode_tps_max"], 242.0)
        self.assertEqual(d1["wall_1024_s"], 4.2)
        self.assertEqual(d1["acc_pct_median"], 80)
        self.assertTrue(d1["recommended"])
        # noise: baselines medians 201/204 -> spread 3/202.5 ~ 1.5%
        self.assertAlmostEqual(d1["noise_frac"], 3.0 / 202.5, places=3)
        self.assertGreater(d1["gain_frac"], d1["noise_frac"])

    def test_slower_different_output_is_changes_output(self):
        d2 = self._row("D2")
        self.assertEqual(d2["label"], bt.CHANGES_OUTPUT)
        self.assertFalse(d2["recommended"])
        self.assertLess(d2["gain_frac"], 0)

    def test_within_noise_is_not_recommended(self):
        v1 = self._row("V1")
        self.assertEqual(v1["label"], bt.LOSSLESS)
        self.assertFalse(v1["recommended"])
        self.assertEqual(len(v1["clamped"]), 1)
        self.assertIn("vram-reserve-mib", v1["clamped"][0])

    def test_failed_to_load_is_marked(self):
        x1 = self._row("X1")
        self.assertFalse(x1["loaded"])
        self.assertTrue(x1["failed"])
        self.assertIn("out of memory", x1["fail_note"])
        self.assertEqual(x1["label"], bt.CHANGES_OUTPUT)
        self.assertFalse(x1["recommended"])

    def test_stq_uses_its_own_baseline_and_rep_spread_noise(self):
        u1 = self._row("U1")
        self.assertEqual(u1["pack"], "stq")
        self.assertEqual(u1["label"], bt.LOSSLESS)
        self.assertTrue(u1["recommended"])
        self.assertEqual(u1["baseline_median_tps"], 321.0)
        self.assertIn("single same-pack baseline", u1["noise_basis"])

    def test_nvfp4_baseline_variation_gives_the_honest_note(self):
        # make one NVFP4 baseline disagree with itself between reps
        runs_path = os.path.join(self.root, "E0-nvfp4-base-b", "svgjs",
                                 "runs.jsonl")
        with open(runs_path, encoding="utf-8") as f:
            runs = [json.loads(l) for l in f if l.strip()]
        runs[2]["text_md5"] = "different"
        with open(runs_path, "w", encoding="utf-8") as f:
            for r in runs:
                f.write(json.dumps(r) + "\n")
        rows = bs.build_findings(bs.parse_sweep(self.root, "s9"))
        d1 = [r for r in rows if r["config"].startswith("D1")][0]
        self.assertEqual(d1["label"], bt.CHANGES_OUTPUT)
        self.assertIn("NVFP4", d1["label_basis"])

    def test_seed_candidates_only_from_recommended_non_routing(self):
        seeds = bs.seed_candidates(self.rows)
        self.assertEqual(seeds.get("spec"), ["12", "16"])
        self.assertNotIn("drafter", seeds)
        # routing knobs never seed even when recommended
        rows = [dict(self._row("D1"), knobs={
            "route-prior": {"value": "0.5", "baseline": None}})]
        self.assertEqual(bs.seed_candidates(rows), {})

    def test_render_rows(self):
        lines = bs.render_rows(self.rows)
        text = "\n".join(lines)
        self.assertIn("Basalt knob sweep on Laplace (verified)", lines[0])
        self.assertIn("D1-nvfp4-spec12", text)
        self.assertIn("RECOMMENDED", text)
        self.assertIn("X1-nvfp4-broken (nvfp4): spec=16 -- not measured", text)
        self.assertIn("clamped: vram-reserve-mib", text)
        self.assertIn("recommendations", lines[-1])

    def test_missing_launch_log_is_a_plain_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                bs.parse_sweep(tmp, "s3")
            self.assertIn("no sweep launch log", str(ctx.exception))

    def test_cmds_folder_supplies_argv_without_a_launch_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "sweep")
            os.makedirs(root)
            _write(os.path.join(root, "cmds-s9", "Q0-nvfp4-x"),
                   "--kv\nint8\n--spec\n9\n")
            _write(os.path.join(root, "launch-s9.log"), "")
            records = bs.parse_sweep(root, "s9")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["argv"],
                             ["--kv", "int8", "--spec", "9"])
            self.assertTrue(records[0]["failed"])


class TestConcParsing(unittest.TestCase):
    def test_conc_records_land_on_the_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _sweep(tmp)
            conc = [{"streams": 1, "rep": 0, "total_tokens": 512,
                     "wall_s": 2.0, "aggregate_tps": 256.0,
                     "per_stream_tps_mean": 256.0, "errors": []},
                    {"streams": 4, "rep": 0, "total_tokens": 2048,
                     "wall_s": 3.0, "aggregate_tps": 682.7,
                     "per_stream_tps_mean": 170.7, "errors": []}]
            _write(os.path.join(root, "C1-nvfp4-maxrun4", "conc",
                                "conc.jsonl"),
                   "".join(json.dumps(c) + "\n" for c in conc))
            _write(os.path.join(root, "C1-nvfp4-maxrun4", "svgjs",
                                "runs.jsonl"), "")
            _write(os.path.join(root, "C1-nvfp4-maxrun4", "svgjs.log"), "")
            with open(os.path.join(root, "launch-s9.log"), "a",
                      encoding="utf-8") as f:
                f.write("C1-nvfp4-maxrun4 unit p32s9-3-3 pid 102: --kv "
                        "int8 --max-running 4\n")
                f.write("C1-nvfp4-maxrun4 loaded in 40s vram 1 cg 1\n")
                f.write("C1-nvfp4-maxrun4 conc exit 0 {}\n")
            rows = bs.build_findings(bs.parse_sweep(root, "s9"))
            c1 = [r for r in rows if r["config"] == "C1-nvfp4-maxrun4"][0]
            self.assertEqual(c1["conc_exit"], 0)
            self.assertEqual(c1["conc"]["streams"], [1, 4])
            self.assertEqual(c1["conc"]["aggregate_tps_best"], 682.7)
            # no svgjs bench data: no recommendation, but still a row
            self.assertFalse(c1["recommended"])
            self.assertIsNone(c1["decode_tps_median"])


class TestFindingsWiring(unittest.TestCase):
    def test_sweep_rows_are_the_verified_s3_window(self):
        rows = {r["config"]: r for r in uf.BASALT_KNOB_SWEEP_ROWS}
        self.assertEqual(len(rows), 36)
        text = uf.render_text()
        self.assertIn(uf.BASALT_KNOB_SWEEP_TITLE, text)
        data = json.loads(uf.as_json())
        self.assertEqual(len(data["basalt_knob_sweep"]["rows"]), 36)
        self.assertEqual(data["basalt_knob_sweep"]["title"],
                         "Basalt knob sweep on Laplace (verified)")
        # swap-guard stopped NVFP4 configs carry no numbers
        for name in ("D0-nvfp4-base", "E0-nvfp4-base-b", "A1-nvfp4-adapt-2-256-070",
                     "S2-nvfp4-spec16", "V5-nvfp4-routeprior"):
            self.assertFalse(rows[name]["loaded"])
            self.assertIsNone(rows[name]["decode_tps_median"])
            self.assertIn("swap guard", rows[name]["fail_note"])
        # memory starved NVFP4 runs are never findings
        for name in ("D2-nvfp4-spec10", "D5-nvfp4-nosuffix", "A5-nvfp4-adapt-off"):
            self.assertFalse(rows[name]["recommended"])
            self.assertIn("not a finding", rows[name]["label_basis"])
        # STQ 2.75 same-window measurements
        self.assertEqual(rows["U0-stq275-spec12-base-b"]["decode_tps_median"], 328.25)
        self.assertEqual(rows["T1-stq275-dflash2"]["label"], "lossless")
        self.assertEqual(rows["T2-stq275-kvq40"]["label"], "changes output")
        self.assertEqual(rows["T4-stq275-routeprior"]["label"], "changes output")
        self.assertEqual(rows["C2-stq275-maxrun4"]["conc"]["aggregate_tps_best"], 608.7)
        self.assertIn("each single chat gets slower", rows["C2-stq275-maxrun4"]["label_basis"])
        self.assertFalse(any(r["recommended"] for r in rows.values()))

    def test_seeded_rows_render_and_serialize(self):
        rows = [{"config": "D0-nvfp4-base", "pack": "nvfp4",
                 "baseline": True, "knobs": {},
                 "decode_tps_median": 201.0, "decode_tps_max": 202.0,
                 "wall_1024_s": 5.09, "acc_pct_median": 76,
                 "identical_across_reps": True, "label": "baseline",
                 "label_basis": "same-window reference config",
                 "loaded": True, "failed": False, "fail_note": None,
                 "clamped": [], "oom_kills": 0, "vram_peak_mib": 15100,
                 "baseline_median_tps": 202.5, "noise_frac": 0.0148,
                 "noise_basis": "x", "gain_frac": None,
                 "recommended": False, "conc": None},
                {"config": "D1-nvfp4-spec12", "pack": "nvfp4",
                 "baseline": False,
                 "knobs": {"spec": {"value": "12", "baseline": None}},
                 "decode_tps_median": 241.0, "decode_tps_max": 242.0,
                 "wall_1024_s": 4.2, "acc_pct_median": 80,
                 "identical_across_reps": True, "label": "lossless",
                 "label_basis": "verified identical output tokens/md5 "
                                "versus the same-window baseline in a "
                                "paired run",
                 "loaded": True, "failed": False, "fail_note": None,
                 "clamped": [], "oom_kills": 0, "vram_peak_mib": 15100,
                 "baseline_median_tps": 202.5, "noise_frac": 0.0148,
                 "noise_basis": "x", "gain_frac": 0.1901,
                 "recommended": True, "conc": None}]
        saved = list(uf.BASALT_KNOB_SWEEP_ROWS)
        try:
            uf.BASALT_KNOB_SWEEP_ROWS[:] = rows
            text = uf.render_text()
            self.assertIn(uf.BASALT_KNOB_SWEEP_TITLE, text)
            self.assertIn("D1-nvfp4-spec12", text)
            self.assertIn("RECOMMENDED", text)
            data = json.loads(uf.as_json())
            self.assertEqual(len(data["basalt_knob_sweep"]["rows"]), 2)
        finally:
            uf.BASALT_KNOB_SWEEP_ROWS[:] = saved
        self.assertEqual(len(uf.BASALT_KNOB_SWEEP_ROWS), 36)


if __name__ == "__main__":
    unittest.main()
