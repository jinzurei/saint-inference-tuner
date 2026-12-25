"""Tests for saint_observer.basalt_tune (t867u): the Basalt knob table,
the labels, the settings store, the bounded sweep and the apply path.

Everything runs against fakes and a throwaway state directory; no GPU,
no server, no real terminal.
"""
import json
import os
import sys
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import basalt_tune as bt
from saint_observer.engines import basalt as basalt_engine

REQUIRED_FLAGS = ("--adapt-every", "--adapt-swaps", "--adapt-decay",
                  "--suffix-draft", "--spec", "--drafter",
                  "--ple-row-cache", "--checkpoint-pool-mib",
                  "--pool-workers", "--prefill-cpu-share", "--kv",
                  "--vram-reserve-mib", "--ram-reserve-mib",
                  "--max-running", "--route-prior", "--route-tail-skip")


class TestKnobTable(unittest.TestCase):
    def test_every_required_flag_is_there(self):
        flags = {k["flag"] for k in bt.KNOBS}
        for flag in REQUIRED_FLAGS:
            self.assertIn(flag, flags)

    def test_every_knob_is_complete(self):
        for k in bt.KNOBS:
            with self.subTest(knob=k["name"]):
                self.assertTrue(k["name"])
                self.assertTrue(k["flag"].startswith("--"))
                for field in ("what", "pros", "cons", "who"):
                    self.assertGreaterEqual(len(k["explain"][field]), 24)
                self.assertTrue(k.get("choices") or k.get("safe_range"))
                self.assertTrue(k["candidates"])
                self.assertIn(k["label"], (bt.LOSSLESS, bt.CHANGES_OUTPUT))
                self.assertTrue(k["label_basis"])

    def test_engine_defaults_match_the_help_text(self):
        d = {k["name"]: k["engine_default"] for k in bt.KNOBS}
        self.assertEqual(d["adapt-every"], 1)
        self.assertEqual(d["adapt-swaps"], 96)
        self.assertEqual(d["adapt-decay"], 0.85)
        self.assertEqual(d["suffix-draft"], 3)
        self.assertEqual(d["ple-row-cache"], 1048576)
        self.assertEqual(d["checkpoint-pool-mib"], 4096)
        self.assertEqual(d["prefill-cpu-share"], 0.6)
        self.assertEqual(d["max-running"], 1)
        self.assertEqual(d["ram-reserve-mib"], 2048)

    def test_routing_knobs_are_never_auto_tuned_and_labeled(self):
        for name in ("route-prior", "route-tail-skip"):
            k = bt.get_knob(name)
            self.assertFalse(k["auto_tune"])
            self.assertEqual(k["label"], bt.CHANGES_OUTPUT)
            self.assertIn("changes output", k["label_basis"])
            self.assertIn("never", k["label_basis"])

    def test_unmeasured_knobs_ship_as_changes_output(self):
        for k in bt.KNOBS:
            with self.subTest(knob=k["name"]):
                self.assertEqual(k["label"], bt.CHANGES_OUTPUT,
                                 "unknown counts as changes output "
                                 "until measured")


class TestValidation(unittest.TestCase):
    def test_int_knob(self):
        k = bt.get_knob("adapt-swaps")
        self.assertEqual(bt.validate_value(k, "256"), 256)
        self.assertEqual(bt.validate_value(k, 192), 192)

    def test_underscores_and_case_in_names(self):
        self.assertEqual(bt.get_knob("adapt_swaps")["name"], "adapt-swaps")

    def test_unknown_knob_names_the_valid_ones(self):
        with self.assertRaises(ValueError) as ctx:
            bt.get_knob("nonsense")
        self.assertIn("adapt-swaps", str(ctx.exception))

    def test_out_of_range_refused_with_the_safe_range(self):
        k = bt.get_knob("adapt-swaps")
        with self.assertRaises(ValueError) as ctx:
            bt.validate_value(k, 9999)
        self.assertIn("safe range", str(ctx.exception))
        self.assertIn("512", str(ctx.exception))

    def test_fractional_int_refused(self):
        with self.assertRaises(ValueError):
            bt.validate_value(bt.get_knob("adapt-every"), 1.5)

    def test_bool_refused(self):
        with self.assertRaises(ValueError):
            bt.validate_value(bt.get_knob("adapt-every"), True)

    def test_float_range(self):
        k = bt.get_knob("adapt-decay")
        self.assertEqual(bt.validate_value(k, "0.9"), 0.9)
        with self.assertRaises(ValueError):
            bt.validate_value(k, 1.5)

    def test_choice_knob(self):
        k = bt.get_knob("drafter")
        self.assertEqual(bt.validate_value(k, "MTP"), "mtp")
        with self.assertRaises(ValueError) as ctx:
            bt.validate_value(k, "eagle")
        self.assertIn("dmtp", str(ctx.exception))

    def test_route_prior_zero_is_under_the_exclusive_floor(self):
        k = bt.get_knob("route-prior")
        self.assertEqual(bt.validate_value(k, 0.5), 0.5)
        with self.assertRaises(ValueError):
            bt.validate_value(k, 0)

    def test_auto_only_where_the_engine_has_one(self):
        self.assertEqual(bt.validate_value(bt.get_knob("pool-workers"),
                                           "auto"), bt.AUTO)
        with self.assertRaises(ValueError):
            bt.validate_value(bt.get_knob("adapt-swaps"), "auto")

    def test_format_value(self):
        self.assertEqual(bt.format_value(None), "auto")
        self.assertEqual(bt.format_value(256), "256")
        self.assertEqual(bt.format_value(0.85), "0.85")
        self.assertEqual(bt.format_value("int8"), "int8")


class TestLabels(unittest.TestCase):
    def test_identical_paired_run_is_lossless(self):
        label, basis = bt.label_from_paired(["aa", "aa"], ["aa", "aa"])
        self.assertEqual(label, bt.LOSSLESS)
        self.assertIn("identical", basis)

    def test_unstable_baseline_stays_changes_output_and_says_why(self):
        label, basis = bt.label_from_paired(["aa", "bb"], ["aa", "aa"])
        self.assertEqual(label, bt.CHANGES_OUTPUT)
        self.assertIn("NVFP4", basis)
        self.assertIn("baseline differ", basis)

    def test_different_candidate_is_changes_output(self):
        label, basis = bt.label_from_paired(["aa", "aa"], ["aa", "cc"])
        self.assertEqual(label, bt.CHANGES_OUTPUT)
        self.assertIn("differed", basis)

    def test_unmeasured_is_changes_output(self):
        label, basis = bt.label_from_paired([], [])
        self.assertEqual(label, bt.CHANGES_OUTPUT)
        self.assertIn("not measured", basis)

    def test_with_labels_upgrades_only_measured_knobs(self):
        rows = bt.with_labels({"adapt-swaps": {
            "baseline_md5s": ["x", "x"], "candidate_md5s": ["x", "x"]}})
        by_name = {k["name"]: k for k in rows}
        self.assertEqual(by_name["adapt-swaps"]["label"], bt.LOSSLESS)
        self.assertEqual(by_name["adapt-every"]["label"],
                         bt.CHANGES_OUTPUT)

    def test_routing_knobs_can_never_be_lossless(self):
        rows = bt.with_labels({"route-prior": {
            "baseline_md5s": ["x", "x"], "candidate_md5s": ["x", "x"]}})
        by_name = {k["name"]: k for k in rows}
        self.assertEqual(by_name["route-prior"]["label"],
                         bt.CHANGES_OUTPUT)


class TestSettingsStore(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="bt-store-")

    def test_roundtrip_and_log(self):
        rec = bt.save_knob("adapt-swaps", 256, None, state_dir=self.dir,
                           via="set")
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": 256})
        with open(rec["log_path"], encoding="utf-8") as f:
            events = [json.loads(x) for x in f if x.strip()]
        self.assertEqual(events[0]["event"], "basalt-knob-set")
        self.assertEqual(events[0]["old_value"], None)
        self.assertEqual(events[0]["new_value"], 256)

    def test_reset_stores_none_and_readback_validates(self):
        bt.save_knob("adapt-swaps", 256, None, state_dir=self.dir)
        bt.save_knob("adapt-swaps", None, 256, state_dir=self.dir,
                     via="reset")
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": None})
        with open(bt.knob_log_path(self.dir), encoding="utf-8") as f:
            events = [json.loads(x) for x in f if x.strip()]
        self.assertEqual([e["event"] for e in events],
                         ["basalt-knob-set", "basalt-knob-reset"])

    def test_auto_value_is_stored_as_none(self):
        bt.save_knob("pool-workers", "auto", 8, state_dir=self.dir)
        self.assertEqual(bt.saved_knobs(self.dir), {"pool-workers": None})

    def test_invalid_value_is_refused_before_any_write(self):
        with self.assertRaises(ValueError):
            bt.save_knob("adapt-swaps", 99999, None, state_dir=self.dir)
        self.assertFalse(os.path.exists(bt.knob_setting_path(self.dir)))

    def test_empty_store_is_empty(self):
        self.assertEqual(bt.saved_knobs(self.dir), {})


class TestArgv(unittest.TestCase):
    def test_knob_flags_skip_auto_and_sort(self):
        flags = bt.knob_flags({"adapt-swaps": 256, "kv": "nvfp4",
                               "spec": None})
        self.assertEqual(flags, ["--adapt-swaps", "256",
                                 "--kv", "nvfp4"])

    def test_apply_knobs_replaces_present_flags(self):
        argv = ["basalt", "serve", "m.basalt", "--kv", "int8",
                "--ram-reserve-mib", "512", "--spec", "12"]
        out = bt.apply_knobs_to_argv(argv, {"kv": "q4_0", "spec": 8,
                                            "adapt-every": 2})
        self.assertEqual(out[out.index("--kv") + 1], "q4_0")
        self.assertEqual(out[out.index("--spec") + 1], "8")
        self.assertEqual(out[out.index("--ram-reserve-mib") + 1], "512")
        self.assertEqual(out[-2:], ["--adapt-every", "2"])

    def test_launch_plan_honors_saved_knobs(self):
        state = tempfile.mkdtemp(prefix="bt-plan-")
        bt.save_knob("adapt-swaps", 256, None, state_dir=state)
        bt.save_knob("vram-reserve-mib", 512, None, state_dir=state)
        plan = basalt_engine.launch_plan(
            "/models/Qwen4-35B-A3B-NVFP4.basalt", log_dir=state,
            total_ram_mib=15078, saved_cap_gib=None,
            mounts_text="", knobs=bt.saved_knobs(state))
        serve = plan["serve_argv"]
        self.assertIn("--adapt-swaps", serve)
        self.assertEqual(serve[serve.index("--adapt-swaps") + 1], "256")
        self.assertEqual(serve[serve.index("--vram-reserve-mib") + 1],
                         "512")
        self.assertEqual(plan["knobs"],
                         {"adapt-swaps": 256, "vram-reserve-mib": 512})

    def test_launch_plan_without_knobs_is_unchanged(self):
        state = tempfile.mkdtemp(prefix="bt-plan-")
        plan = basalt_engine.launch_plan(
            "/models/Qwen4-35B-A3B-NVFP4.basalt", log_dir=state,
            total_ram_mib=15078, saved_cap_gib=None,
            mounts_text="", knobs={})
        self.assertNotIn("--adapt-swaps", plan["serve_argv"])
        self.assertEqual(plan["knobs"], {})


class FakeRunner:
    """A scripted sweep runner: tta/tps/md5 per override set."""

    def __init__(self, tta_base=2.0, gains=None, tta=True, md5="m0"):
        self.tta_base = tta_base
        self.gains = gains or {}        # (knob, value) -> tta multiplier
        self.tta = tta
        self.md5 = md5
        self.calls = []

    def __call__(self, overrides, rep):
        self.calls.append(dict(overrides))
        mult = 1.0
        for name, value in overrides.items():
            mult *= self.gains.get((name, value), 1.0)
        tta = self.tta_base * mult if self.tta else None
        tps = (100.0 / mult) if not self.tta else 300.0 / mult
        return {"tta_seconds": tta, "tok_per_s": tps,
                "output_md5": self.md5}


class TestCoordinateDescent(unittest.TestCase):
    def test_adopts_the_winning_candidate_one_knob_at_a_time(self):
        runner = FakeRunner(gains={("adapt-swaps", 256): 0.8,
                                   ("adapt-decay", 0.9): 0.9})
        prop = bt.coordinate_descent(
            runner, knobs=["adapt-swaps", "adapt-decay"], reps=3)
        self.assertEqual(prop["overrides"],
                         {"adapt-swaps": 256, "adapt-decay": 0.9})
        self.assertEqual(prop["ranked_by"], bt.RANK_TTA)
        self.assertAlmostEqual(prop["winner"]["tta_seconds"], 2.0 * 0.72)
        self.assertFalse(prop["near_optimal"])

    def test_coordinate_descent_starts_from_the_current_best(self):
        runner = FakeRunner(gains={("adapt-swaps", 256): 0.8,
                                   ("adapt-decay", 0.9): 0.9})
        prop = bt.coordinate_descent(
            runner, knobs=["adapt-swaps", "adapt-decay"], reps=1)
        # once adapt-swaps=256 was adopted, every adapt-decay trial ran
        # on top of it (one knob at a time from the current best)
        adopted_at = max(i for i, c in enumerate(runner.calls)
                         if c == {"adapt-swaps": 256})
        decay_trials = [c for c in runner.calls[adopted_at + 1:]
                        if "adapt-decay" in c]
        self.assertEqual(len(decay_trials), 5)
        for call in decay_trials:
            self.assertEqual(call.get("adapt-swaps"), 256)
        self.assertEqual(prop["overrides"],
                         {"adapt-swaps": 256, "adapt-decay": 0.9})

    def test_gains_under_the_noise_band_are_not_adopted(self):
        runner = FakeRunner(gains={("adapt-swaps", 256): 0.995})
        prop = bt.coordinate_descent(runner, knobs=["adapt-swaps"],
                                     reps=3, noise_frac=0.02)
        self.assertEqual(prop["overrides"], {})
        self.assertTrue(prop["near_optimal"])

    def test_baseline_is_measured_before_and_after(self):
        runner = FakeRunner(gains={("adapt-swaps", 256): 0.8})
        bt.coordinate_descent(runner, knobs=["adapt-swaps"], reps=2)
        empty = [i for i, c in enumerate(runner.calls) if c == {}]
        # reps before plus reps after, and the after pair comes last
        self.assertEqual(len(empty), 4)
        self.assertEqual(empty[-2:], [len(runner.calls) - 2,
                                      len(runner.calls) - 1])

    def test_tok_s_ranking_when_no_time_to_answer(self):
        runner = FakeRunner(tta=False, gains={("adapt-swaps", 256): 0.8})
        prop = bt.coordinate_descent(runner, knobs=["adapt-swaps"],
                                     reps=3)
        self.assertEqual(prop["ranked_by"], bt.RANK_TPS)
        self.assertEqual(prop["overrides"], {"adapt-swaps": 256})

    def test_routing_knobs_are_swept_only_when_opted_in(self):
        runner = FakeRunner(gains={("route-prior", 0.5): 0.5})
        prop = bt.coordinate_descent(runner, reps=1)
        self.assertNotIn("route-prior", prop["overrides"])
        self.assertEqual([t for t in prop["tried"]
                          if t["knob"] == "route-prior"], [])
        prop2 = bt.coordinate_descent(runner, reps=1,
                                      include_output_changing=True)
        self.assertEqual(prop2["overrides"].get("route-prior"), 0.5)
        self.assertTrue(prop2["include_output_changing"])

    def test_bad_runner_and_bad_reps_refused(self):
        with self.assertRaises(ValueError):
            bt.coordinate_descent(None)
        with self.assertRaises(ValueError):
            bt.coordinate_descent(FakeRunner(), reps=0)

    def test_label_and_drift_are_in_the_proposal(self):
        runner = FakeRunner(gains={("adapt-swaps", 256): 0.8})
        prop = bt.coordinate_descent(runner, knobs=["adapt-swaps"],
                                     reps=2)
        self.assertEqual(prop["label"], bt.LOSSLESS)   # same md5 faked
        self.assertEqual(prop["baseline_drift_frac"], 0.0)
        self.assertIn("advice", prop)


class TestProposalFile(unittest.TestCase):
    def test_unique_names_never_overwrite(self):
        d = tempfile.mkdtemp(prefix="bt-prop-")
        prop = {"schema": 1, "kind": "saint-basalt-tune-proposal",
                "overrides": {}}
        p1 = bt.write_proposal(prop, state_dir=d,
                               iso="2026-12-15T01:02:03Z")
        p2 = bt.write_proposal(prop, state_dir=d,
                               iso="2026-12-15T01:02:03Z")
        self.assertNotEqual(p1, p2)
        with open(p1, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["kind"],
                             "saint-basalt-tune-proposal")
        self.assertTrue(os.path.exists(p2))


class TestApplyProposal(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="bt-apply-")

    def _proposal(self, overrides, tta_base=2.0):
        return {"overrides": overrides, "ranked_by": bt.RANK_TTA,
                "baseline": {"tta_seconds": tta_base, "tok_per_s": 300.0}}

    def test_nothing_to_apply_when_near_optimal(self):
        io = bt.TuneIo(state_dir=self.dir, has_tty=lambda: True,
                       ask=lambda p: "y\n")
        lines = []
        res = bt.apply_proposal(self._proposal({}), io, lines)
        self.assertFalse(res["applied"])
        self.assertIn("near optimal", res["reason"])

    def test_declined_writes_nothing(self):
        io = bt.TuneIo(state_dir=self.dir, has_tty=lambda: True,
                       ask=lambda p: "n\n")
        lines = []
        res = bt.apply_proposal(self._proposal({"adapt-swaps": 256}),
                                io, lines)
        self.assertFalse(res["applied"])
        self.assertEqual(res["reason"], "not approved")
        self.assertFalse(os.path.exists(bt.knob_setting_path(self.dir)))

    def test_no_terminal_refused(self):
        io = bt.TuneIo(state_dir=self.dir, has_tty=lambda: False)
        lines = []
        res = bt.apply_proposal(self._proposal({"adapt-swaps": 256}),
                                io, lines)
        self.assertFalse(res["applied"])
        self.assertEqual(res["reason"], "no terminal")

    def test_approved_and_better_is_kept_and_logged(self):
        io = bt.TuneIo(state_dir=self.dir, has_tty=lambda: True,
                       ask=lambda p: "y\n",
                       measure=lambda ov: {"tta_seconds": 1.5,
                                           "tok_per_s": 380.0})
        lines = []
        res = bt.apply_proposal(self._proposal({"adapt-swaps": 256}),
                                io, lines)
        self.assertTrue(res["applied"])
        self.assertTrue(res["kept"])
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": 256})
        with open(bt.knob_log_path(self.dir), encoding="utf-8") as f:
            events = [json.loads(x) for x in f if x.strip()]
        self.assertEqual([e["event"] for e in events],
                         ["basalt-knob-tune-apply"])
        self.assertTrue(any("kept" in l for l in lines))

    def test_approved_and_not_better_reverts_by_itself(self):
        bt.save_knob("adapt-swaps", 96, None, state_dir=self.dir)
        io = bt.TuneIo(state_dir=self.dir, has_tty=lambda: True,
                       ask=lambda p: "y\n",
                       measure=lambda ov: {"tta_seconds": 2.5,
                                           "tok_per_s": 200.0})
        lines = []
        res = bt.apply_proposal(self._proposal({"adapt-swaps": 256}),
                                io, lines)
        self.assertTrue(res["applied"])
        self.assertTrue(res["reverted"])
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": 96})
        with open(bt.knob_log_path(self.dir), encoding="utf-8") as f:
            events = [json.loads(x) for x in f if x.strip()]
        kinds = [e["event"] for e in events]
        self.assertEqual(kinds, ["basalt-knob-set",
                                 "basalt-knob-tune-apply",
                                 "basalt-knob-tune-revert"])
        self.assertTrue(any("reverted by itself" in l for l in lines))

    def test_yes_skips_the_terminal(self):
        io = bt.TuneIo(state_dir=self.dir, has_tty=lambda: False)
        lines = []
        res = bt.apply_proposal(self._proposal({"adapt-swaps": 256}),
                                io, lines, approved_already=True)
        self.assertTrue(res["applied"])
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": 256})


class TestRender(unittest.TestCase):
    def test_render_proposal(self):
        runner = FakeRunner(gains={("adapt-swaps", 256): 0.8})
        prop = bt.coordinate_descent(runner, knobs=["adapt-swaps"],
                                     reps=2)
        text = bt.render_proposal(prop, path="/x/proposal.json")
        self.assertIn("adapt-swaps = 256", text)
        self.assertIn("same-window baseline", text)
        self.assertIn("time to answer", text)
        self.assertIn("advice only", text)
        self.assertIn("saint-tuner tune basalt --apply", text)

    def test_render_show_lists_every_knob(self):
        d = tempfile.mkdtemp(prefix="bt-show-")
        bt.save_knob("adapt-swaps", 256, None, state_dir=d)
        rows = bt.show_rows(d)
        self.assertEqual(len(rows), len(bt.KNOBS))
        row = next(r for r in rows if r["name"] == "adapt-swaps")
        self.assertEqual(row["current"], "256")
        self.assertFalse(row["current_is_auto"])
        self.assertEqual(row["engine_default"], "96")
        self.assertIn("0 to 512", row["safe_range"])
        self.assertEqual(row["label"], bt.CHANGES_OUTPUT)
        text = bt.render_show(rows)
        self.assertIn("adapt-swaps", text)
        self.assertIn("safe range", text)


if __name__ == "__main__":
    unittest.main()
