"""Tests for saint_profiles and saint_report. Fixtures are built in code in
temp dirs; the real data/ and profiles/ dirs are never touched."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import profiles as sp
from saint_observer import report as sr

T0 = 1765000000.0
PROD_FLAGS = {"--no-op-offload": True, "--cache-ram": "0",
              "--spec-draft-n-max": "1", "--n-cpu-moe": "22"}

FIXTURE_PROFILES = {
    "schema_version": 1,
    "profiles": [
        {"id": "long-win",
         "config": {"--no-op-offload": True},
         "regime": {"prompt": "long", "zram": "green", "machine_use": "inference",
                    "load": "*", "drafter": "*"},
         "metrics": {"ttft_s": 16.9, "ttft_s_baseline": 28.8},
         "gate": {"rule": "nopo wins long-prompt TTFT", "threshold": 5.0},
         "evidence": "the project's measurement reports", "status": "measured"},
        {"id": "short-lose",
         "config": {"--no-op-offload": False},
         "regime": {"prompt": "short", "drafter": "ok", "zram": "green",
                    "machine_use": "inference", "load": "*"},
         "metrics": {"decode_win_pct": 4.76},
         "gate": {"rule": "dropping nopo wins short decode by >1pt",
                  "metric": "decode_win_pct", "threshold": 1.0},
         "evidence": "the project's measurement reports", "status": "measured"},
        {"id": "zram-red",
         "config": {},
         "regime": {"zram": "red", "load": "*", "prompt": "*", "drafter": "*",
                    "machine_use": "*"},
         "metrics": {},
         "gate": {"rule": "guard", "threshold": 0},
         "evidence": "the project's measurement reports", "status": "unmeasured"},
    ],
}


def make_profiles_file(tmp):
    p = os.path.join(tmp, "profiles.json")
    with open(p, "w") as f:
        json.dump(FIXTURE_PROFILES, f)
    return p


def ident(t, h):
    return {"type": "ident", "t": t, "identity_hash": h, "key_flags": PROD_FLAGS,
            "unit_md5": "abc", "unit_active": "active"}


def regime(t, mu="inference", z="green", contaminated=False):
    return {"type": "regime", "t": t, "machine_use": mu, "zram": z,
            "session_source": "direct", "lab": 0, "engine_up": True,
            "contaminated": contaminated}


def prompt_line(t, n=300, tps=600.0):
    return {"type": "logline", "t": t, "line": "prompt eval time = ...",
            "prompt": {"ms": 500.0, "n": n, "tps": tps}}


def decode_line(t, tps=42.0):
    return {"type": "logline", "t": t, "line": "eval time = ...",
            "decode": {"ms": 1000.0, "n": 42, "tps": tps}}


def draft_line(t, mean_len=1.92):
    return {"type": "logline", "t": t, "line": "draft acceptance ...",
            "draft": {"rate": 0.5, "accepted": 10, "generated": 20,
                      "mean_len": mean_len}}


def synthetic_day():
    """One day: idents (with a change), green windows, a zram red episode,
    one contaminated window, short-prompt traffic with drafts, a gap, and a
    malformed line."""
    recs = [ident(T0, "hashAAA")]
    for i in range(60):  # 1 h of green inference windows, 60 s apart
        recs.append(regime(T0 + i * 60.0, contaminated=(i == 10)))
    for i in range(3):  # zram red episode (after the green hour, contiguous)
        recs.append(regime(T0 + 3660.0 + i * 60.0, z="red"))
    for i in range(4):  # short prompts with the drafter resident
        t = T0 + 100.0 + i * 120.0
        recs += [prompt_line(t, n=200 + 100 * i), decode_line(t + 1),
                 draft_line(t + 2)]
    recs.append(ident(T0 + 1800.0, "hashBBB"))  # identity change event
    recs.append({"type": "note", "t": T0 + 3900.0, "msg": "gap follows"})
    recs.append({"type": "note", "t": T0 + 7500.0, "msg": "after gap"})
    return recs


def write_day(tmp, recs, date="2026-12-07", extra_lines=()):
    d = os.path.join(tmp, "data")
    os.makedirs(d)
    p = os.path.join(d, "observer-%s.jsonl" % date)
    with open(p, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
        f.writelines(l + "\n" for l in extra_lines)
    return d


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = make_profiles_file(self.tmp.name)

    def test_valid_fixture_loads(self):
        profs = sp.load_profiles(self.path)
        self.assertEqual(len(profs), 3)
        self.assertEqual(profs[0]["id"], "long-win")

    def test_example_file_loads(self):
        p = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "profiles", "profiles.example.json")
        profs = sp.load_profiles(p)
        self.assertTrue(all(x["status"] in sp.STATUSES for x in profs))
        self.assertTrue(any(x["status"] == "measured" for x in profs))

    def _dump(self, doc):
        p = os.path.join(self.tmp.name, "bad.json")
        with open(p, "w") as f:
            json.dump(doc, f)
        return p

    def _bad(self, mutate):
        doc = json.loads(json.dumps(FIXTURE_PROFILES))
        mutate(doc)
        return self._dump(doc)

    def test_unknown_schema_version_rejected(self):
        with self.assertRaises(ValueError):
            sp.load_profiles(self._bad(lambda d: d.update(schema_version=2)))

    def test_invalid_profiles(self):
        cases = [
            lambda d: d.pop("profiles"),
            lambda d: d.update(profiles={}),
            lambda d: d["profiles"][0].pop("id"),
            lambda d: d["profiles"][0].update(config=["not", "a", "dict"]),
            lambda d: d["profiles"][0]["regime"].update(prompt=3),
            lambda d: d["profiles"][0]["metrics"].update(ttft_s="fast"),
            lambda d: d["profiles"][0]["gate"].pop("threshold"),
            lambda d: d["profiles"][0]["gate"].update(threshold="high"),
            lambda d: d["profiles"][1].update(gate={"rule": "r", "threshold": 1,
                                                    "metric": "nope"}),
            lambda d: d["profiles"][0].update(status="guessed"),
            lambda d: d["profiles"][0].update(evidence=""),
        ]
        for i, mutate in enumerate(cases):
            with self.assertRaises(ValueError, msg="case %d" % i):
                sp.load_profiles(self._bad(mutate))

    def test_match_regime(self):
        cell = {"prompt": "long", "zram": "green", "machine_use": "inference",
                "load": "*", "drafter": "*"}
        self.assertTrue(sp.match_regime(cell, {"prompt": "long", "zram": "green",
                                               "machine_use": "inference"}))
        self.assertFalse(sp.match_regime(cell, {"prompt": "short",
                                                "zram": "green",
                                                "machine_use": "inference"}))
        # a specified axis missing from the observed label does not match
        self.assertFalse(sp.match_regime(cell, {"zram": "green"}))


class MismatchTests(unittest.TestCase):
    def setUp(self):
        self.profs = sp.validate_profile(FIXTURE_PROFILES["profiles"][0], 0) and \
            [sp.validate_profile(p, i) for i, p in
             enumerate(FIXTURE_PROFILES["profiles"])]

    def test_match_confirms_choice(self):
        ev = sr.evaluate_profiles(
            {"prompt": "long", "zram": "green", "machine_use": "inference",
             "drafter": "na"}, PROD_FLAGS, self.profs)
        self.assertEqual(ev["summary"], "match")
        self.assertEqual(ev["findings"][0]["verdict"], "match")

    def test_mismatch_with_evidence(self):
        ev = sr.evaluate_profiles(
            {"prompt": "short", "drafter": "ok", "zram": "green",
             "machine_use": "inference"}, PROD_FLAGS, self.profs)
        self.assertEqual(ev["summary"], "MISMATCH")
        f = ev["findings"][0]
        self.assertEqual(f["verdict"], "mismatch")
        self.assertEqual(f["evidence"], "the project's measurement reports")
        self.assertEqual(f["margin"], 4.76)
        self.assertGreater(f["margin"], f["threshold"])
        self.assertEqual(f["config_diff"]["--no-op-offload"], [True, False])

    def test_no_mismatch_when_already_on_winning_config(self):
        flags = dict(PROD_FLAGS)
        flags.pop("--no-op-offload")
        ev = sr.evaluate_profiles(
            {"prompt": "short", "drafter": "ok", "zram": "green",
             "machine_use": "inference"}, flags, self.profs)
        self.assertEqual(ev["summary"], "match")

    def test_within_gate_not_a_mismatch(self):
        profs = json.loads(json.dumps(FIXTURE_PROFILES["profiles"]))
        profs[1]["metrics"]["decode_win_pct"] = 0.5  # under the 1.0 gate
        ev = sr.evaluate_profiles(
            {"prompt": "short", "drafter": "ok", "zram": "green",
             "machine_use": "inference"}, PROD_FLAGS, profs)
        self.assertEqual(ev["findings"][0]["verdict"], "differs-within-gate")
        self.assertNotEqual(ev["summary"], "MISMATCH")

    def test_unmeasured(self):
        ev = sr.evaluate_profiles({"zram": "red", "machine_use": "inference",
                                   "drafter": "na"}, PROD_FLAGS, self.profs)
        self.assertEqual(ev["summary"], "unmeasured")

    def test_no_profile(self):
        ev = sr.evaluate_profiles({"zram": "green", "machine_use": "gaming",
                                   "drafter": "na"}, PROD_FLAGS, self.profs)
        self.assertEqual(ev["summary"], "no profile")
        self.assertEqual(ev["findings"], [])


class ReportTests(unittest.TestCase):
    DATE = "2026-12-07"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.profiles = make_profiles_file(self.tmp.name)
        self.data = write_day(self.tmp.name, synthetic_day(), self.DATE,
                              extra_lines=["this is not json"])
        self.out = os.path.join(self.tmp.name, "reports")

    def build(self):
        return sr.build_report(self.DATE, self.data, self.profiles)

    def test_report_sections(self):
        rep = self.build()
        h = rep["header"]
        self.assertEqual(h["identity_hashes"], ["hashAAA", "hashBBB"])
        self.assertEqual(h["change_events"], 1)
        self.assertEqual(h["n_gaps"], 1)
        self.assertGreater(h["coverage_pct"], 0)
        self.assertAlmostEqual(h["contaminated_pct"], 1 / 63 * 100, places=1)
        self.assertEqual(h["observed_config"], PROD_FLAGS)
        # zram red episode in guard flags
        eps = rep["guard_flags"]
        self.assertEqual(len(eps), 1)
        self.assertEqual(eps[0]["level"], "red")
        self.assertEqual(eps[0]["n_windows"], 3)
        # request stats joined to the green regime window, source=log
        rows = {r["regime"]: r for r in rep["request_stats"]}
        green = rows["inference/green"]
        self.assertEqual(green["source"], "log")
        self.assertEqual(green["n_prompt"], 4)
        self.assertEqual(green["n_decode"], 4)
        self.assertEqual(green["n_draft"], 4)
        self.assertEqual(green["prompt_n_med"], 350)
        # mismatch table: short+drafter green row flags the measured mismatch,
        # red row is unmeasured
        m = {r["regime"]: r for r in rep["mismatch"]}
        self.assertEqual(m["inference/green"]["summary"], "MISMATCH")
        self.assertEqual(m["inference/green"]["findings"][0]["evidence"],
                         "the project's measurement reports")
        self.assertEqual(m["inference/red"]["summary"], "unmeasured")
        self.assertEqual(rep["data_quality"]["malformed_lines"], 1)

    def test_malformed_only_lines_never_crash(self):
        d = os.path.join(self.tmp.name, "data2")
        os.makedirs(d)
        p = os.path.join(d, "observer-%s.jsonl" % self.DATE)
        with open(p, "w") as f:
            f.write("garbage\n{\"no\": \"t\"}\n[]\n")
        rep = sr.build_report(self.DATE, d, self.profiles)
        self.assertEqual(rep["data_quality"]["malformed_lines"], 3)
        self.assertEqual(rep["header"]["coverage_pct"], 0)

    def test_outputs_and_refusal_to_overwrite(self):
        md1, js1 = sr.main(["--date", self.DATE, "--data-dir", self.data,
                            "--profiles", self.profiles, "--out-dir", self.out])
        self.assertTrue(md1.endswith("report-%s.md" % self.DATE))
        with open(md1) as f:
            md_text = f.read()
        self.assertIn("## 5. Mismatch table", md_text)
        self.assertIn("MISMATCH", md_text)
        self.assertIn("the project's measurement reports", md_text)
        self.assertIn("unmeasured", md_text)
        self.assertIn("zram **red** episode", md_text)
        with open(js1) as f:
            self.assertEqual(json.load(f)["date"], self.DATE)
        # a second run must not overwrite: new suffixed files, originals intact
        md2, js2 = sr.main(["--date", self.DATE, "--data-dir", self.data,
                            "--profiles", self.profiles, "--out-dir", self.out])
        self.assertTrue(md2.endswith("report-%s-1.md" % self.DATE))
        self.assertTrue(js2.endswith("report-%s-1.json" % self.DATE))
        with open(md1) as f:
            self.assertEqual(f.read(), md_text)
        self.assertNotEqual(md1, md2)


if __name__ == "__main__":
    unittest.main()
