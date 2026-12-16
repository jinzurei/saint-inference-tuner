"""Tests for saint_observer.guided_start (Phase 22).

All runs use injected fakes (hardware dict, scan function, recommender,
terminal, clock) and a state directory under pytest's tmp_path. Nothing
is deleted; fake model files stay in place.
"""
import contextlib
import io
import json
import os
import sys
import types
import unittest

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

from saint_observer import cli
from saint_observer import find_models as fm
from saint_observer import guided_start as gs

HW = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_total_mib": 16380.0,
      "vram_free_mib": 15000.0, "ram_total_mib": 65536.0,
      "ram_free_mib": 40000.0, "notes": []}

STAMP = ("20261211T101112Z", "2026-12-11T10:11:12Z")

ENGINE_ROW = {"engine": "llama.cpp", "installed": True, "support": "yes",
              "memory_fit": {"verdict": "yes", "detail": "fits"},
              "decode_tps": 33.7, "basis": "measured on this machine",
              "note": None,
              "lay": {"what": "The reference local engine build.",
                      "pros": "Runs GGUF files as they are.",
                      "cons": "Not the fastest option for every card.",
                      "who": "Everyone starting out."}}


def make_model(tmp_path, size=4096):
    path = tmp_path / "models" / "demo.gguf"
    os.makedirs(path.parent, exist_ok=True)
    with open(path, "xb") as f:
        f.write(b"\0" * size)
    return str(path)


def make_deps(tmp_path, model_path=None, answers=None, tty=False):
    models = []
    if model_path:
        verdict, reason = fm.fit_verdict(os.stat(model_path).st_size, HW)
        models.append(fm.FoundModel(
            path=model_path, size_bytes=os.stat(model_path).st_size,
            format="gguf", source="models-dir",
            label=os.path.basename(model_path), parts=[model_path],
            fit={"verdict": verdict, "reason": reason},
            lay=fm.format_lay("gguf")))
    result = fm.ScanResult(models=models, notes=[], searched=[],
                           hardware=HW)
    answers = list(answers or [])
    return gs.Deps(
        hardware=HW,
        scan_fn=lambda dirs: result,
        recommend_fn=lambda machine, model: {"engine_rows": [ENGINE_ROW],
                                             "not_installed": []},
        cpu_fn=lambda: {"physical_cores": 8, "p_cores": 8, "e_cores": 0,
                        "is_hybrid": False},
        has_tty=lambda: tty,
        tty_input=lambda prompt: answers.pop(0) if answers else None,
        clock=lambda: STAMP)


def make_args(tmp_path, **kw):
    base = dict(dirs=None, model=None, expert=False, json=False,
                apply=False, yes=False, state_dir=str(tmp_path / "state"))
    base.update(kw)
    return types.SimpleNamespace(**base)


def files_under(root):
    out = []
    for d, _, files in os.walk(root):
        for n in files:
            out.append(os.path.join(d, n))
    return sorted(out)


def run(args, deps):
    out, err = io.StringIO(), io.StringIO()
    code = gs.run(args, out=out, err=err, deps=deps)
    return code, out.getvalue(), err.getvalue()


class TestAdviceOnly(object):
    def test_advice_only_writes_nothing(self, tmp_path):
        model = make_model(tmp_path)
        deps = make_deps(tmp_path, model)
        code, out, err = run(make_args(tmp_path), deps)
        assert code == 0
        assert "Saint guided start" in out
        assert "advice only: nothing was written" in out
        assert not os.path.exists(str(tmp_path / "state"))

    def test_json_plan_shape_and_lay_on_every_action(self, tmp_path):
        model = make_model(tmp_path)
        code, out, _ = run(make_args(tmp_path, json=True),
                           make_deps(tmp_path, model))
        assert code == 0
        d = json.loads(out)
        assert d["advice_only"] is True
        assert set(d["lay"]) == {"what", "pros", "cons", "who"}
        assert d["actions"]
        for a in d["actions"]:
            for key in ("what", "pros", "cons", "who"):
                assert isinstance(a[key], str) and a[key].strip(), (a["id"], key)

    def test_missing_named_model_exits_2(self, tmp_path):
        code, _, err = run(make_args(tmp_path,
                                     model=str(tmp_path / "nope.gguf")),
                           make_deps(tmp_path))
        assert code == 2
        assert "not found" in err

    def test_expert_mode_adds_numbers(self, tmp_path):
        model = make_model(tmp_path)
        code, plain, _ = run(make_args(tmp_path), make_deps(tmp_path, model))
        code2, expert, _ = run(make_args(tmp_path, expert=True),
                               make_deps(tmp_path, model))
        assert code == code2 == 0
        assert "numbers:" not in plain
        assert "numbers:" in expert


class TestApplyGate(object):
    def test_apply_without_yes_and_without_tty_refuses(self, tmp_path):
        model = make_model(tmp_path)
        args = make_args(tmp_path, apply=True, yes=False)
        code, out, err = run(args, make_deps(tmp_path, model, tty=False))
        assert code == 2
        assert "refused" in err
        assert not os.path.exists(args.state_dir)      # nothing written

    def test_apply_with_a_terminal_no_writes_nothing(self, tmp_path):
        model = make_model(tmp_path)
        args = make_args(tmp_path, apply=True, yes=False)
        code, out, _ = run(args, make_deps(tmp_path, model, answers=["n\n"],
                                           tty=True))
        assert code == 2
        assert "Not applied" in out
        assert not os.path.exists(args.state_dir)

    def test_apply_with_yes_writes_backup_audit_profile(self, tmp_path):
        model = make_model(tmp_path)
        before = listing = None
        with open(model, "rb") as f:
            before_bytes = f.read()
        before_mtime = os.stat(model).st_mtime_ns
        args = make_args(tmp_path, apply=True, yes=True)
        code, out, err = run(args, make_deps(tmp_path, model))
        assert code == 0, err
        files = files_under(args.state_dir)
        profiles = [f for f in files if "/profiles/" in f]
        backups = [f for f in files if "/backups/" in f]
        audits = [f for f in files if f.endswith("guided-start-audit.jsonl")]
        assert len(profiles) == len(backups) == len(audits) == 1
        assert STAMP[0] in profiles[0] and STAMP[0] in backups[0]
        # Rollback command printed, never overwrites (mv -n), model untouched.
        assert "mv -n %s" % profiles[0] in out
        with open(model, "rb") as f:
            assert f.read() == before_bytes
        assert os.stat(model).st_mtime_ns == before_mtime
        # The profile is valid JSON and names the model.
        with open(profiles[0], encoding="utf-8") as f:
            profile = json.load(f)
        assert profile["model"] == model
        assert profile["kind"] == "saint-guided-start-profile"
        # The audit log is append-only JSONL with one record.
        with open(audits[0], encoding="utf-8") as f:
            rec = json.loads(f.readline())
        assert rec["event"] == "guided-start-apply"
        assert rec["profile"] == profiles[0]

    def test_a_second_apply_never_overwrites(self, tmp_path):
        model = make_model(tmp_path)
        args = make_args(tmp_path, apply=True, yes=True)
        assert run(args, make_deps(tmp_path, model))[0] == 0
        assert run(args, make_deps(tmp_path, model))[0] == 0
        names = files_under(args.state_dir)
        profiles = [f for f in names if "/profiles/" in f]
        assert len(profiles) == 2                    # a fresh name, no overwrite
        with open(os.path.join(args.state_dir, "guided-start-audit.jsonl"),
                  encoding="utf-8") as f:
            assert len(f.read().splitlines()) == 2   # appended, never rewritten

    def test_interactive_y_on_a_tty_applies(self, tmp_path):
        model = make_model(tmp_path)
        args = make_args(tmp_path, apply=True, yes=False)
        code, out, _ = run(args, make_deps(tmp_path, model, answers=["y\n"],
                                           tty=True))
        assert code == 0
        assert os.path.exists(args.state_dir)


class TestCliWiring(object):
    def test_cli_start_advice_only(self, tmp_path, capsys):
        code = cli.main(["start", "--dirs", str(tmp_path)])
        out = capsys.readouterr().out
        assert code == 0
        assert "Saint guided start" in out

    def test_cli_start_apply_without_yes_exits_2(self, tmp_path, capsys):
        code = cli.main(["start", "--apply",
                         "--state-dir", str(tmp_path / "st")])
        captured = capsys.readouterr()
        assert code == 2
        assert "refused" in captured.err
        assert not os.path.exists(str(tmp_path / "st"))


class TestStartCLIModes(unittest.TestCase):
    def test_default_is_simple_and_expert_adds_numbers(self):
        outputs = []
        for flags in ([], ["--expert"]):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli.main(["start", "--dirs", "/dev/null", *flags])
            self.assertEqual(code, 0)
            outputs.append(out.getvalue())
        self.assertNotIn("numbers:", outputs[0])
        self.assertIn("numbers:", outputs[1])


class TestDoesNotFitPlainAdvice(object):
    """A too-big model must still give a plain recommendation, on a
    small GPU and on a CPU-only PC, without expert mode."""

    OVER_PLAN = {
        "model": "demo.gguf", "fits": False, "top": None, "candidates": [],
        "n_fitting": 0, "rejected": [], "split": None, "cap_gib": 10.0,
        "vram_total_mib": 0.0, "notes": [],
        "over_limit": {
            "message": ("over the limit: demo.gguf does not fit this "
                        "card and memory setting in any layout Saint "
                        "tried"),
            "closest_vram_mib": None,
            "fixes": [
                "a smaller quant of this model, or a smaller pack, "
                "reads fewer bytes per token and needs less room",
                "a lower context size shrinks the KV cache",
            ],
        },
    }

    DENSE_PLAN = {
        "model": "demo.gguf", "fits": None, "top": None, "candidates": [],
        "n_fitting": 0, "rejected": [], "split": None, "cap_gib": 10.0,
        "vram_total_mib": 0.0, "notes": [],
        "dense_advice": [
            "Try a smaller quant for this model.",
            "For llama.cpp, use -ngl N to choose how many layers go on "
            "the GPU.",
        ],
    }

    FITTING_PLAN = {
        "model": "demo.gguf", "fits": True,
        "top": {"kv": "f16", "kv_label": None, "context": 4096,
                "load_mode": "mmap", "batch": None, "argv": [],
                "vram_mib": 100.0, "ram_gib": 4.0, "est_tps": None,
                "speed_basis": "estimate", "estimates_basis": "estimate",
                "gpu_layers": [0], "cpu_layers": []},
        "candidates": [], "n_fitting": 1, "rejected": [],
        "split": "1 layer on the GPU, 0 on the CPU",
        "cap_gib": 10.0, "vram_total_mib": 16380.0, "notes": [],
    }

    def _deps(self, tmp_path, hw, autofit_plan, verdict="too-big"):
        path = tmp_path / "models" / "demo.gguf"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with open(path, "xb") as f:
                f.write(b"\0" * 4096)
        found = fm.FoundModel(
            path=str(path), size_bytes=4096,
            format="gguf", source="models-dir",
            label="demo.gguf", parts=[str(path)],
            fit={"verdict": verdict, "reason": "test fixture"},
            lay=fm.format_lay("gguf"))
        result = fm.ScanResult(models=[found], notes=[], searched=[],
                               hardware=hw)
        return gs.Deps(
            hardware=hw, scan_fn=lambda dirs: result,
            recommend_fn=lambda machine, model: {"engine_rows": [],
                                                 "not_installed": []},
            cpu_fn=lambda: {}, has_tty=lambda: False, clock=lambda: STAMP,
            autofit_fn=lambda chosen, h, cap: autofit_plan)

    def test_small_gpu_too_big_shows_plain_ways_out(self, tmp_path):
        deps = self._deps(tmp_path, HW, dict(self.OVER_PLAN))
        code, out, _ = run(make_args(tmp_path), deps)
        assert code == 0
        plan = gs.build_plan(deps=deps)
        autofit_act = next(a for a in plan.actions if a["id"] == "autofit")
        plain = autofit_act["plain"]
        assert "does not fit" in plain
        assert "smaller quant" in plain
        assert "lower context" in plain
        assert "tok/s" not in plain           # no invented speed claims
        # visible in the default (simple) CLI output, without --expert
        assert "what to try:" in out
        assert "smaller quant" in out
        assert "numbers:" not in out
        # the expert details still carry the full numbers block
        assert "over the limit" in autofit_act["expert"]

    def test_cpu_only_too_big_names_the_pc_not_a_card(self, tmp_path):
        cpu_hw = {k: v for k, v in HW.items()
                  if k not in ("gpu_name", "vram_total_mib",
                               "vram_free_mib")}
        deps = self._deps(tmp_path, cpu_hw, dict(self.OVER_PLAN))
        code, out, _ = run(make_args(tmp_path), deps)
        assert code == 0
        plan = gs.build_plan(deps=deps)
        autofit_act = next(a for a in plan.actions if a["id"] == "autofit")
        assert "this PC" in autofit_act["plain"]
        assert "this card" not in autofit_act["plain"]
        assert "smaller quant" in out

    def test_dense_too_big_shows_plain_advice(self, tmp_path):
        deps = self._deps(tmp_path, HW, dict(self.DENSE_PLAN))
        plan = gs.build_plan(deps=deps)
        autofit_act = next(a for a in plan.actions if a["id"] == "autofit")
        assert "too big for this PC as-is" in autofit_act["plain"]
        assert "smaller quant" in autofit_act["plain"]

    def test_fitting_model_has_no_plain_dead_end_field(self, tmp_path):
        deps = self._deps(tmp_path, HW, dict(self.FITTING_PLAN))
        plan = gs.build_plan(deps=deps)
        autofit_act = next(a for a in plan.actions if a["id"] == "autofit")
        assert autofit_act is not None
        assert "plain" not in autofit_act
