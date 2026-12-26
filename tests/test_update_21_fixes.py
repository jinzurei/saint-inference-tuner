import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from saint_observer import cli, identity, share_card, share_profile  # noqa: E402
from saint_observer.cache_hillclimb import evaluate  # noqa: E402
from saint_observer.cache_replay_convert import convert  # noqa: E402

ROOT = Path("/tmp/saint-v2.1-fix-20261226-024140/unit")
ROOT.mkdir(parents=True, exist_ok=True)


def turn(key="a", kind="cold", ms=10, tokens=None, **fields):
    row = dict(id=key, kind=kind, tokens=tokens or [1, 2, 3], ttft_ms=ms,
               prompt_tokens=100, cached_tokens=0 if kind == "cold" else 80)
    row.update(fields)
    return row


def run_cli(argv, stdin=""):
    out, err = io.StringIO(), io.StringIO()
    with patch("sys.stdin", io.StringIO(stdin)), redirect_stdout(out), redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class ReplayConvertPipeTests(unittest.TestCase):
    def setUp(self):
        self.traces = {
            "cache": {
                "a": {"n": 9, "cached": 0, "tokens": [1, 2], "ttft": 0.02, "decode_tok_s": 9.7, "peak_gb": 12},
                "b": {"n": 10, "cached": 8, "tokens": [1, 2], "ttft": 0.005, "tool_ok": True},
            },
            "trial": {
                "a": {"n": 9, "cached": 0, "tokens": [1, 2], "ttft": 0.01, "decode_tps": 11.2, "peak_gb": 11},
                "b": {"n": 10, "cached": 8, "tokens": [1, 2], "ttft": 0.004, "tool_ok": True},
            },
        }
        self.manifest = {"a": "cold", "b": "repeat"}
        self.trace_path = ROOT / "traces.json"
        self.manifest_path = ROOT / "manifest.json"
        self.trace_path.write_text(json.dumps(self.traces))
        self.manifest_path.write_text(json.dumps(self.manifest))

    def test_convert_stdout_is_json_without_json_flag(self):
        code, out, err = run_cli([
            "prompt-cache", "--replay-convert", str(self.trace_path),
            "--manifest", str(self.manifest_path),
        ])
        self.assertEqual(code, 0)
        parsed = json.loads(out)
        self.assertEqual(parsed["baseline"], "cache")
        self.assertNotIn("Why it helps", out)
        self.assertIn("Why it helps", err)
        self.assertEqual(parsed["runs"]["cache"][0]["decode_tok_s"], 9.7)

    def test_convert_stdout_is_json_with_json_flag(self):
        code, out, err = run_cli([
            "prompt-cache", "--replay-convert", str(self.trace_path),
            "--manifest", str(self.manifest_path), "--json",
        ])
        self.assertEqual(code, 0)
        parsed = json.loads(out)
        self.assertNotIn("why_coverage", parsed)
        code2, out2, err2 = run_cli(["prompt-cache", "--replay", "-"], stdin=out)
        self.assertEqual(code2, 0, err2)
        self.assertIn("replay:", out2)


class MemoryCapTests(unittest.TestCase):
    def payload(self, base_peak=10, cand_peak=12, drop_cand=False, drop_base=False):
        base = turn(peak_gb=base_peak)
        cand = turn(ms=5, peak_gb=cand_peak)
        if drop_base:
            base.pop("peak_gb")
        if drop_cand:
            cand.pop("peak_gb")
        return json.dumps({"baseline": "base", "runs": {"base": [base], "fast": [cand]}})

    def test_nan_inf_and_nonpositive_caps_exit_2(self):
        data = self.payload()
        for cap in ("nan", "inf", "-inf", "0", "-1"):
            with self.subTest(cap=cap):
                code, out, err = run_cli(["prompt-cache", "--replay", "-", "--memory-cap-gb=%s" % cap], stdin=data)
                self.assertEqual(code, 2)
                self.assertIn("--memory-cap-gb must be a positive finite number", err)

    def test_baseline_over_cap_names_the_cap(self):
        code, out, err = run_cli(
            ["prompt-cache", "--replay", "-", "--memory-cap-gb", "8"],
            stdin=self.payload(base_peak=20, cand_peak=4),
        )
        self.assertEqual(code, 2)
        self.assertIn("baseline exceeded the memory cap", err)
        self.assertNotIn("baseline must have successful tool results", err)

    def test_missing_peak_is_rejected_under_cap(self):
        code, out, err = run_cli(
            ["prompt-cache", "--replay", "-", "--memory-cap-gb", "30", "--json"],
            stdin=self.payload(drop_cand=True),
        )
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertTrue(report["candidates"]["fast"]["missing_peak_gb"])
        self.assertFalse(report["candidates"]["fast"]["eligible"])
        self.assertEqual(report["winner"], "base")

    def test_baseline_missing_peak_exits_2(self):
        code, out, err = run_cli(
            ["prompt-cache", "--replay", "-", "--memory-cap-gb", "30"],
            stdin=self.payload(drop_base=True),
        )
        self.assertEqual(code, 2)
        self.assertIn("baseline is missing peak_gb", err)

    def test_valid_cap_filters_candidate(self):
        report = evaluate(json.loads(self.payload(base_peak=10, cand_peak=40)), memory_cap_gb=20)
        self.assertTrue(report["candidates"]["fast"]["over_memory_cap"])
        self.assertEqual(report["winner"], "base")


class TradeoffAndDiffTests(unittest.TestCase):
    def test_tradeoff_summary_in_json_and_text(self):
        data = {
            "baseline": "base",
            "runs": {
                "base": [
                    turn("a", "cold", ms=992180, peak_gb=32.3, decode_tok_s=9.7),
                    turn("b", "repeat", ms=162, peak_gb=32.2),
                ],
                "fast": [
                    turn("a", "cold", ms=500000, peak_gb=20, decode_tps=12.5),
                    turn("b", "repeat", ms=100, peak_gb=20),
                ],
            },
        }
        raw = json.dumps(data)
        code, out, err = run_cli(["prompt-cache", "--replay", "-", "--json"], stdin=raw)
        self.assertEqual(code, 0, err)
        trade = json.loads(out)["candidates"]["base"]["tradeoff"]
        self.assertAlmostEqual(trade["cold_ttft_s"], 992.18)
        self.assertAlmostEqual(trade["warm_ttft_s"], 0.162)
        self.assertAlmostEqual(trade["decode_tps"], 9.7)
        self.assertAlmostEqual(trade["peak_gb"], 32.3)
        code, out, err = run_cli(["prompt-cache", "--replay", "-"], stdin=raw)
        self.assertEqual(code, 0, err)
        self.assertIn("Trade-off:", out)
        self.assertIn("cold prefill", out)
        self.assertIn("warm TTFT", out)
        self.assertIn("decode", out)
        self.assertIn("peak RAM", out)

    def test_token_divergence_reports_ids(self):
        data = {
            "baseline": "base",
            "runs": {
                "base": [turn(tokens=[7, 8, 9], text="hello world")],
                "changed": [turn(ms=1, tokens=[7, 4, 9], text="hello there")],
            },
        }
        code, out, err = run_cli(["prompt-cache", "--replay", "-"], stdin=json.dumps(data))
        self.assertEqual(code, 0, err)
        self.assertIn("baseline token 8, candidate token 4", out)
        self.assertIn("hello world", out)
        self.assertIn("hello there", out)

    def test_tool_diff_reports_expected_and_actual(self):
        data = {
            "baseline": "base",
            "runs": {
                "base": [turn("f", "tool", tool_ok=True, tool_name="read", tool_status="ok", tool_result="done")],
                "fast": [turn("f", "tool", ms=1, tool_ok=False, tool_name="write", tool_status="error", tool_result="no")],
            },
        }
        code, out, err = run_cli(["prompt-cache", "--replay", "-", "--json"], stdin=json.dumps(data))
        self.assertEqual(code, 0, err)
        diff = json.loads(out)["candidates"]["fast"]["tool_diffs"][0]
        self.assertEqual(diff["id"], "f")
        self.assertEqual(diff["expected"]["tool_name"], "read")
        self.assertEqual(diff["actual"]["tool_name"], "write")
        code, out, err = run_cli(["prompt-cache", "--replay", "-"], stdin=json.dumps(data))
        self.assertIn("Tool call differed on turn f", out)

    def test_identity_reports_diverging_tokens(self):
        report = identity.compare(
            {"p1": {"tokens": [1, 2, 3], "text": "abc"}},
            {"p1": {"tokens": [1, 9, 3], "text": "axc"}},
        )
        item = report["per_prompt"]["p1"]
        self.assertEqual(item["first_divergence"], 1)
        self.assertEqual(item["baseline_token"], 2)
        self.assertEqual(item["candidate_token"], 9)
        self.assertEqual(item["baseline_text_snippet"], "abc")


class DescriptiveCardTests(unittest.TestCase):
    def profile(self):
        return share_profile.validate_descriptive_profile({
            "model": "Muse-Glimmer-1.5-30B",
            "weights": "LayerFit MLX 6bit",
            "context": 262144,
            "engine": "mlx-vlm",
            "prefill_step": 2048,
            "draft": "DFlash-2 4bit",
            "block": 5,
            "reuse": "exact KV+draft",
            "cold_ttft_s": 992.18,
            "warm_ttft_s": 0.162,
            "peak_gb": 32.33,
        })

    def test_descriptive_rows_hide_llama_cpp_fields_and_dense_label(self):
        card = share_profile.descriptive_card_profile(self.profile())
        rows = share_card.summary_rows(card, [], False, False)
        labels = [k for k, _ in rows]
        values = " ".join(v for _, v in rows)
        self.assertNotIn("GPU layers", labels)
        self.assertNotIn("KV cache", labels)
        self.assertNotIn("Load mode", labels)
        self.assertNotIn("Dense", values)
        self.assertIn("LayerFit MLX 6bit weights", values)
        self.assertIn("Cold TTFT", labels)
        self.assertIn("Warm TTFT", labels)
        self.assertIn("Peak memory", labels)

    def test_architecture_overrides_workload(self):
        clean = share_profile.validate_descriptive_profile({
            "engine": "mlx-vlm", "context": 4096, "weights": "q6", "architecture": "MoE",
        })
        rows = dict(share_card.summary_rows(share_profile.descriptive_card_profile(clean), [], False, False))
        self.assertEqual(rows["Workload"], "MoE")

    def test_descriptive_png_has_no_qr_labels(self):
        card = share_profile.descriptive_card_profile(self.profile())
        png = share_card.render_share_card_png("descriptive, not applied", card, [], False, card_title="Descriptive, not applied")
        path = ROOT / "descriptive-card.png"
        if not path.exists():
            path.write_bytes(png)
        self.assertTrue(png.startswith(b"\x89PNG"))
        lines = "\n".join(share_card.card_lines(card, [], False))
        self.assertNotIn("GPU layers", lines)
        self.assertNotIn("Dense model", lines)


class WriteCardTests(unittest.TestCase):
    def test_write_card_from_winner(self):
        data = {
            "baseline": "base",
            "engine": "mlx-vlm",
            "model": "Muse-Glimmer-1.5-30B",
            "weights": "LayerFit MLX 6bit",
            "context": 262144,
            "runs": {
                "base": [
                    turn("a", "cold", ms=992180, peak_gb=32.3, decode_tok_s=9.7),
                    turn("b", "repeat", ms=162, peak_gb=32.2),
                ],
                "fast": [
                    turn("a", "cold", ms=900000, peak_gb=30, decode_tps=10.1),
                    turn("b", "repeat", ms=150, peak_gb=30),
                ],
            },
        }
        target = ROOT / ("winner-%s" % os.getpid())
        code, out, err = run_cli(
            ["prompt-cache", "--replay", "-", "--write-card", str(target)],
            stdin=json.dumps(data),
        )
        self.assertEqual(code, 0, err)
        profile = json.loads(Path(str(target) + ".json").read_text())
        self.assertEqual(share_profile.validate_descriptive_profile(profile)["kind"], "descriptive")
        self.assertIn("warm_ttft_s", profile)
        self.assertIn("cold_ttft_s", profile)
        self.assertIn("decode_tps", profile)
        self.assertIn("peak_gb", profile)
        self.assertIn("agreement", profile)
        self.assertTrue(Path(str(target) + ".png").read_bytes().startswith(b"\x89PNG"))
        out, err = io.StringIO(), io.StringIO()
        try:
            with redirect_stdout(out), redirect_stderr(err):
                code = cli.main(["prompt-cache", "--help"])
        except SystemExit as exc:
            code = exc.code
        self.assertEqual(code, 0)
        self.assertIn("--write-card", out.getvalue())


if __name__ == "__main__":
    unittest.main()

