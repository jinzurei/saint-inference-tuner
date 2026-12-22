"""Expert menu coverage audit for saint-tuner cli-ui (2026-12-16).

Every Update 2 CLI feature that belongs in the interactive terminal UI is
reachable from the expert menu. Live engine sweeps (tune), server slot writes
(snapshot save/restore), service restarts (apply/rollback), the observer poll
loop (run), the simple guided view (start), the web UI (ui), and the cli-ui
entry point itself stay outside the menu. All checks run in process with
injected streams and simulated OS sensors; nothing is deleted.
"""
import argparse
import contextlib
import io
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402  keeps any temp folders under TMPDIR
from saint_observer import cli, cli_ui  # noqa: E402

INTENTIONALLY_SEPARATE = {
    "run", "apply", "rollback", "tune", "start", "ui", "cli-ui", "share", "import",
    "studio",
}

COMMAND_TO_FEATURE = {
    "once": ("once",),
    "check": ("check",),
    "report": ("report",),
    "rotate-logs": ("rotate-logs",),
    "gguf-audit": ("gguf-audit",),
    "weight-audit": ("weight-audit",),
    "weight-tune": ("weight-tune",),
    "snapshot": ("snapshot-describe", "snapshot-verify", "snapshot-speedup",
                 "snapshot-restore-proof"),
    "reasoning-guard": ("reasoning-guard",),
    "thinking-budget": ("thinking-budget",),
    "gpu-unlock": ("gpu-unlock",),
    "bench-engines": ("bench-engines",),
    "route": ("route",),
    "export-results": ("export",),
    "cold-experts": ("cold-experts",),
    "cold-stream": ("cold-stream",),
    "bandwidth-pool": ("bandwidth-pool",),
    "bandwidth-runtime": ("bandwidth-runtime",),
    "roofline": ("roofline",),
    "find-models": ("find-models",),
    "ascend": ("ascend",),
    "autofit": ("autofit",),
    "cuda-runtime-check": ("cuda-runtime-check",),
    "speedcheck": ("speedcheck",),
    "ab33-replay": ("ab33-replay",),
    "findings": ("findings", "benchmarks"),
    "graph-bar": ("graph-bar",),
    "memory": ("memory",),
    "diagnose": ("diagnose",),
    "basalt": ("basalt",),
    "os": ("os",),
    "idle-hardware": ("idle-hardware",),
    "igpu-check": ("igpu-check",),
    "npu-check": ("npu-check",),
    "second-gpu": ("second-gpu",),
    "cpu-topology": ("cpu-topology",),
    "nvfp4-hints": ("nvfp4-hints",),
    "loop-plan": ("loop-plan",),
    "loop-drafting": ("loop-drafting",),
    "memtruth": ("memtruth",),
    "output-labels": ("output-labels",),
    "identity": ("identity",),
    "tensor-split": ("tensor-split",),
    "optane-snapshot": ("optane-snapshot",),
    "optane-experts": ("optane-experts",),
    "idle-drafter": ("idle-drafter",),
    "cliff-replay": ("cliff-replay",),
    "cache-miss-warning": ("cache-miss-warning",),
    "cliff-sampler": ("cliff-sampler",),
    "profile-slow": ("profile-slow",),
    "profile-store": ("profile-store",),
    "specdecode": ("specdecode",),
    "draft-policy": ("draft-policy",),
    "cost-model": ("cost-model",),
    "spec-candidates": ("spec-candidates",),
    "spec-policy": ("spec-policy",),
    "spec-run": ("spec-run",),
    "restart-manager": ("restart-manager",),
    "metrics-source": ("metrics-source",),
    "dio-check": ("dio-check",),
    "headroom": ("headroom",),
    "time-to-answer": ("time-to-answer",),
    "speed-levers": ("speed-levers",),
    "turboquant": ("turboquant",),
    "upgrade-stacker": ("upgrade-stacker",),
    "prompt-cache": ("prompt-cache",),
    "reuse-hints": ("reuse-hints",),
    "batch-tuning": ("batch-tuning",),
    "engine-catalog": ("engine-catalog",),
    "check-updates": ("engine-updates",),
    "engines": ("engine-updates",),
    "buckwell": ("buckwell",),
    "engine-recommender": ("engine-recommender",),
    "ternary-kernel": ("ternary-kernel",),
    "launch-snippets": ("launch-snippets",),
    "describe": ("describe",),
}


def menu_number(fid):
    return str(next(i for i, (name, _) in enumerate(cli_ui.EXPERT_FEATURES, 1)
                    if name == fid))


class CliUiMenuCoverageTests(unittest.TestCase):
    def test_every_cli_subcommand_is_either_excluded_or_in_expert_menu(self):
        ap = cli.build_parser("saint-tuner")
        subcommands = []
        for action in ap._actions:
            if isinstance(action, argparse._SubParsersAction):
                subcommands = list(action.choices.keys())
        self.assertEqual(set(subcommands) - INTENTIONALLY_SEPARATE,
                         set(COMMAND_TO_FEATURE.keys()))
        menu_ids = {fid for fid, _ in cli_ui.EXPERT_FEATURES}
        for fid in ("engine-recommender",):
            self.assertIn(fid, menu_ids)
        for cmd, fids in COMMAND_TO_FEATURE.items():
            for fid in fids:
                with self.subTest(command=cmd, feature=fid):
                    self.assertIn(fid, menu_ids)

    def test_every_menu_entry_has_a_handler_and_expert_menu_lists_it(self):
        for fid, _title in cli_ui.EXPERT_FEATURES:
            with self.subTest(feature=fid):
                handler = getattr(cli_ui.CliUi, "show_" + fid.replace("-", "_"), None)
                self.assertTrue(callable(handler), fid)
        sensor = {"os": "linux", "features": {}}
        plan = {"hardware": {}, "cpu": {}, "memory": {}, "models_found": 0,
                "chosen_model": {}, "actions": [], "notes": [], "os_notes": []}
        deps = cli_ui.CliUiDeps(plan_fn=lambda: plan, os_sensor=sensor)
        out = io.StringIO()
        ui = cli_ui.CliUi(stdin=io.StringIO(), stdout=out, stderr=io.StringIO(),
                          deps=deps, is_tty=lambda: True)
        ui.expert_menu()
        text = out.getvalue()
        for i, (_fid, title) in enumerate(cli_ui.EXPERT_FEATURES, 1):
            self.assertIn("%d. %s" % (i, title), text)
        self.assertIn("%d. Back to simple view" % (len(cli_ui.EXPERT_FEATURES) + 1), text)
        self.assertIn("%d. Quit" % (len(cli_ui.EXPERT_FEATURES) + 2), text)

    def test_cli_help_summaries_match_expert_menu_and_snapshot_actions(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
            cli.build_parser("saint-tuner").parse_args(["cli-ui", "--help"])
        self.assertEqual(cm.exception.code, 0)
        help_text = " ".join(out.getvalue().split())
        for phrase in ("Update 2 findings", "tensor-split advice",
                       "read-only caller-supplied profile store",
                       "snapshot contents, restore-proof, verify and speedup",
                       "find-models", "log rotation", "describe JSON manifest",
                       "specdecode counter comparison",
                       "local metrics-path fallback parsing",
                       "direct-I/O recorded-pair keep-or-revert check",
                       "copy-only local agent-CLI launch snippets",
                       "output identity from two caller-supplied token files",
                       "caller-supplied n-gram RAM residency and prefix reuse hints",
                       "paired speed check replay",
                       "looped-model storage A/B replay",
                       "per-workload draft policy",
                       "per-step draft length policy and live early stop replay",
                       "one observer sample"):
            self.assertIn(phrase, help_text)
        self.assertNotIn("\u2014", help_text)
        self.assertNotIn("\u2013", help_text)

        top_out = io.StringIO()
        with contextlib.redirect_stdout(top_out), self.assertRaises(SystemExit):
            cli.build_parser("saint-tuner").parse_args(["--help"])
        top_help = " ".join(top_out.getvalue().split())
        # argparse may wrap a help line at a hyphen when the longest
        # subcommand name narrows the help column; unwrap before checking.
        self.assertIn("save, restore, verify, speedup, describe or restore-proof",
                      top_help.replace("- ", "-"))


if __name__ == "__main__":
    unittest.main()
