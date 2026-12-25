"""Tests for the saint-tuner tune and saint-tuner basalt commands
(t867u): the auto-tune sweep with a fake runner and the manual knob
controls, all against a throwaway state directory. No GPU, no server,
no real terminal.
"""
import io
import json
import os
import sys
import tempfile
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import basalt_tune as bt
from saint_observer import cli


def tune_args(**kw):
    base = dict(target="basalt", pack=None, port=None, log_dir=None,
                knobs=None, reps=2, noise=0.02,
                include_output_changing=False, apply=False, yes=False,
                json=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


def basalt_args(action, name=None, value=None, yes=False, json=False):
    return types.SimpleNamespace(basalt_action=action, name=name,
                                 value=value, yes=yes, json=json)


def fake_runner(gains=None, tta_base=2.0):
    gains = gains or {}

    def run(overrides, rep):
        mult = 1.0
        for name, value in overrides.items():
            mult *= gains.get((name, value), 1.0)
        return {"tta_seconds": tta_base * mult,
                "tok_per_s": 300.0 / mult, "output_md5": "same"}
    return run


class TestTuneCommand(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="bt-cli-tune-")

    def test_real_run_needs_a_pack(self):
        err = io.StringIO()
        rc = bt.cmd_tune(tune_args(), out=io.StringIO(), err=err,
                         io=bt.TuneIo(state_dir=self.dir))
        self.assertEqual(rc, 2)
        self.assertIn("--pack", err.getvalue())

    def test_wrong_target_refused(self):
        err = io.StringIO()
        rc = bt.cmd_tune(tune_args(target="llama"),
                         out=io.StringIO(), err=err,
                         io=bt.TuneIo(state_dir=self.dir),
                         runner=fake_runner())
        self.assertEqual(rc, 2)

    def test_sweep_writes_a_proposal_and_applies_nothing(self):
        out = io.StringIO()
        io_ = bt.TuneIo(state_dir=self.dir)
        rc = bt.cmd_tune(tune_args(knobs="adapt-swaps", reps=2),
                         out=out, err=io.StringIO(), io=io_,
                         runner=fake_runner({("adapt-swaps", 256): 0.8}))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("proposal", text)
        self.assertIn("adapt-swaps = 256", text)
        self.assertIn("advice only", text)
        proposals = [n for n in os.listdir(self.dir)
                     if n.startswith("basalt-tune-proposal-")]
        self.assertEqual(len(proposals), 1)
        # advice only: no knob was saved
        self.assertEqual(bt.saved_knobs(self.dir), {})

    def test_apply_with_yes_keeps_a_measured_gain(self):
        out = io.StringIO()
        io_ = bt.TuneIo(
            state_dir=self.dir,
            measure=lambda ov: {"tta_seconds": 1.4, "tok_per_s": 400.0})
        rc = bt.cmd_tune(tune_args(knobs="adapt-swaps", reps=1,
                                   apply=True, yes=True),
                         out=out, err=io.StringIO(), io=io_,
                         runner=fake_runner({("adapt-swaps", 256): 0.7}))
        self.assertEqual(rc, 0)
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": 256})
        self.assertIn("kept", out.getvalue())

    def test_apply_reverts_when_the_remeasure_finds_no_gain(self):
        out = io.StringIO()
        io_ = bt.TuneIo(
            state_dir=self.dir,
            measure=lambda ov: {"tta_seconds": 2.2, "tok_per_s": 250.0})
        rc = bt.cmd_tune(tune_args(knobs="adapt-swaps", reps=1,
                                   apply=True, yes=True),
                         out=out, err=io.StringIO(), io=io_,
                         runner=fake_runner({("adapt-swaps", 256): 0.7}))
        self.assertEqual(rc, 0)      # applied, then reverted by itself
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": None})
        self.assertIn("reverted by itself", out.getvalue())
        with open(bt.knob_log_path(self.dir), encoding="utf-8") as f:
            events = [json.loads(x) for x in f if x.strip()]
        self.assertEqual([e["event"] for e in events],
                         ["basalt-knob-tune-apply",
                          "basalt-knob-tune-revert"])

    def test_apply_declined_writes_nothing(self):
        out = io.StringIO()
        io_ = bt.TuneIo(state_dir=self.dir, has_tty=lambda: True,
                        ask=lambda p: "n\n")
        rc = bt.cmd_tune(tune_args(knobs="adapt-swaps", reps=1,
                                   apply=True),
                         out=out, err=io.StringIO(), io=io_,
                         runner=fake_runner({("adapt-swaps", 256): 0.7}))
        self.assertEqual(rc, 2)
        self.assertEqual(bt.saved_knobs(self.dir), {})
        self.assertIn("Not applied", out.getvalue())


class TestBasaltCommand(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="bt-cli-basalt-")

    def _io(self, ask=None, tty=True):
        return bt.TuneIo(state_dir=self.dir, has_tty=lambda: tty,
                         ask=ask)

    def test_show_lists_every_knob(self):
        out = io.StringIO()
        rc = bt.cmd_basalt(basalt_args("show"), out=out,
                           err=io.StringIO(), io=self._io())
        self.assertEqual(rc, 0)
        text = out.getvalue()
        for name in bt.knob_names():
            self.assertIn(name, text)
        self.assertIn("safe range", text)
        self.assertIn("changes output", text)
        self.assertIn("engine default", text)

    def test_show_json(self):
        out = io.StringIO()
        rc = bt.cmd_basalt(basalt_args("show", json=True), out=out,
                           err=io.StringIO(), io=self._io())
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(len(data["knobs"]), len(bt.KNOBS))

    def test_set_validates_against_the_safe_range(self):
        err = io.StringIO()
        rc = bt.cmd_basalt(basalt_args("set", "adapt-swaps", "99999"),
                           out=io.StringIO(), err=err,
                           io=self._io(ask=lambda p: "y\n"))
        self.assertEqual(rc, 2)
        self.assertIn("safe range", err.getvalue())
        self.assertEqual(bt.saved_knobs(self.dir), {})

    def test_set_unknown_knob_refused(self):
        err = io.StringIO()
        rc = bt.cmd_basalt(basalt_args("set", "turbo", "1"),
                           out=io.StringIO(), err=err,
                           io=self._io(ask=lambda p: "y\n"))
        self.assertEqual(rc, 2)
        self.assertIn("unknown Basalt knob", err.getvalue())

    def test_set_needs_a_value(self):
        err = io.StringIO()
        rc = bt.cmd_basalt(basalt_args("set", "adapt-swaps", None),
                           out=io.StringIO(), err=err, io=self._io())
        self.assertEqual(rc, 2)

    def test_set_approved_saves_and_logs(self):
        out = io.StringIO()
        rc = bt.cmd_basalt(basalt_args("set", "adapt-swaps", "256"),
                           out=out, err=io.StringIO(),
                           io=self._io(ask=lambda p: "y\n"))
        self.assertEqual(rc, 0)
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": 256})
        self.assertIn("Saved and logged", out.getvalue())
        # and the launch argv honors it
        from saint_observer.engines import basalt as basalt_engine
        plan = basalt_engine.launch_plan(
            "/models/Qwen4-35B-A3B-NVFP4.basalt", log_dir=self.dir,
            total_ram_mib=15078, saved_cap_gib=None, mounts_text="",
            knobs=bt.saved_knobs(self.dir))
        self.assertIn("--adapt-swaps", plan["serve_argv"])

    def test_set_declined_writes_nothing(self):
        out = io.StringIO()
        rc = bt.cmd_basalt(basalt_args("set", "adapt-swaps", "256"),
                           out=out, err=io.StringIO(),
                           io=self._io(ask=lambda p: "no\n"))
        self.assertEqual(rc, 2)
        self.assertEqual(bt.saved_knobs(self.dir), {})
        self.assertIn("Not saved", out.getvalue())

    def test_set_without_terminal_needs_yes(self):
        err = io.StringIO()
        rc = bt.cmd_basalt(basalt_args("set", "adapt-swaps", "256"),
                           out=io.StringIO(), err=err,
                           io=self._io(tty=False))
        self.assertEqual(rc, 2)
        self.assertEqual(bt.saved_knobs(self.dir), {})
        out = io.StringIO()
        rc = bt.cmd_basalt(basalt_args("set", "adapt-swaps", "256",
                                       yes=True),
                           out=out, err=io.StringIO(),
                           io=self._io(tty=False))
        self.assertEqual(rc, 0)
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": 256})

    def test_reset_goes_back_to_auto(self):
        bt.save_knob("adapt-swaps", 256, None, state_dir=self.dir)
        out = io.StringIO()
        rc = bt.cmd_basalt(basalt_args("reset", "adapt-swaps", yes=True),
                           out=out, err=io.StringIO(), io=self._io())
        self.assertEqual(rc, 0)
        self.assertEqual(bt.saved_knobs(self.dir), {"adapt-swaps": None})
        # show reports auto again
        rows = bt.show_rows(self.dir)
        row = next(r for r in rows if r["name"] == "adapt-swaps")
        self.assertTrue(row["current_is_auto"])

    def test_choice_and_float_values(self):
        rc = bt.cmd_basalt(basalt_args("set", "drafter", "mtp", yes=True),
                           out=io.StringIO(), err=io.StringIO(),
                           io=self._io())
        self.assertEqual(rc, 0)
        rc = bt.cmd_basalt(basalt_args("set", "adapt-decay", "0.9",
                                       yes=True),
                           out=io.StringIO(), err=io.StringIO(),
                           io=self._io())
        self.assertEqual(rc, 0)
        self.assertEqual(bt.saved_knobs(self.dir),
                         {"drafter": "mtp", "adapt-decay": 0.9})


class TestCliRegistration(unittest.TestCase):
    def test_subcommands_parse(self):
        a = cli.build_parser().parse_args(["tune", "basalt", "--reps", "5"])
        self.assertEqual(a.command, "tune")
        self.assertEqual(a.target, "basalt")
        self.assertEqual(a.reps, 5)
        a = cli.build_parser().parse_args(["basalt", "set",
                                           "adapt-swaps", "256"])
        self.assertEqual(a.command, "basalt")
        self.assertEqual(a.basalt_action, "set")
        self.assertEqual(a.name, "adapt-swaps")
        self.assertEqual(a.value, "256")

    def test_help_mentions_every_knob_command(self):
        parser = cli.build_parser()
        text = parser.format_help()
        self.assertIn("tune", text)
        self.assertIn("basalt", text)


if __name__ == "__main__":
    unittest.main()
