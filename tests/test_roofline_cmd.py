"""Tests for saint_observer.roofline_cmd."""

import contextlib
import io
import json
import unittest

from saint_observer import roofline_cmd, cli


class TestRooflineLay(unittest.TestCase):
    def test_roofline_lay_keys_and_length(self):
        lay = roofline_cmd.ROOFLINE_LAY
        self.assertEqual(set(lay.keys()), {"what", "pros", "cons", "who"})
        for key in ("what", "pros", "cons", "who"):
            self.assertGreaterEqual(
                len(lay[key]), 24, f"lay['{key}'] is shorter than 24 characters"
            )


class TestCeilingMath(unittest.TestCase):
    def test_ceiling_with_supplied_bandwidth(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            bandwidth_gbs=448,
            measured_tps=40,
        )
        self.assertIsNotNone(result["ceiling"])
        expected_ceiling = 448e9 / (2 * 2**30)
        self.assertAlmostEqual(
            result["ceiling"]["ceiling_tps"], expected_ceiling, places=6
        )
        self.assertAlmostEqual(
            result["fraction_reached"], 40 / expected_ceiling, places=6
        )

    def test_basis_supplied_by_you(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            bandwidth_gbs=448,
        )
        self.assertIsNotNone(result["ceiling"])
        self.assertEqual(result["ceiling"]["bandwidth_basis"], "supplied by you")

    def test_basis_spec_sheet_ceiling(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            gpu="NVIDIA GeForce RTX 5060 Ti",
        )
        self.assertIsNotNone(result["ceiling"])
        self.assertEqual(
            result["ceiling"]["bandwidth_basis"], "spec-sheet ceiling"
        )

    def test_fraction_reached_equals_measured_over_ceiling(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            bandwidth_gbs=448,
            measured_tps=100,
        )
        ceiling_tps = result["ceiling"]["ceiling_tps"]
        self.assertAlmostEqual(result["fraction_reached"], 100 / ceiling_tps, places=6)

    def test_fraction_above_one_adds_note(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            bandwidth_gbs=448,
            measured_tps=500,
        )
        self.assertGreater(result["fraction_reached"], 1.0)
        self.assertTrue(
            any("Fraction reached exceeds 100%" in n for n in result["notes"]),
            f"Expected a note about fraction > 100%, got: {result['notes']}",
        )

    def test_unknown_bandwidth_gives_ceiling_none(self):
        result = roofline_cmd.analyze(active_gib=2.0)
        self.assertIsNone(result["ceiling"])
        self.assertTrue(
            any("--bandwidth-gbs" in n for n in result["notes"]),
            f"Expected note mentioning --bandwidth-gbs, got: {result['notes']}",
        )
        self.assertTrue(len(result["known_gpus"]) > 0)

    def test_unknown_gpu_gives_note_and_no_ceiling(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            gpu="Fake GPU 9999",
        )
        self.assertIsNone(result["ceiling"])
        self.assertTrue(
            any("Fake GPU 9999" in n for n in result["notes"]),
            f"Expected note about unknown GPU, got: {result['notes']}",
        )


class TestDraftGuard(unittest.TestCase):
    def test_guard_on(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            bandwidth_gbs=448,
            acceptance=0.9,
            draft_cost=0.2,
        )
        self.assertIsNotNone(result["guard"])
        self.assertEqual(result["guard"]["drafting"], "on")

    def test_guard_off(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            bandwidth_gbs=448,
            acceptance=0.05,
            draft_cost=0.2,
        )
        self.assertIsNotNone(result["guard"])
        self.assertEqual(result["guard"]["drafting"], "off")

    def test_value_error_when_only_acceptance_given(self):
        with self.assertRaises(ValueError):
            roofline_cmd.analyze(
                active_gib=2.0,
                bandwidth_gbs=448,
                acceptance=0.9,
            )

    def test_value_error_when_only_draft_cost_given(self):
        with self.assertRaises(ValueError):
            roofline_cmd.analyze(
                active_gib=2.0,
                bandwidth_gbs=448,
                draft_cost=0.2,
            )


class TestValidation(unittest.TestCase):
    def test_value_error_active_gib_zero(self):
        with self.assertRaises(ValueError):
            roofline_cmd.analyze(active_gib=0)

    def test_value_error_negative_bandwidth(self):
        with self.assertRaises(ValueError):
            roofline_cmd.analyze(bandwidth_gbs=-100)

    def test_value_error_bool_active_gib(self):
        with self.assertRaises(ValueError):
            roofline_cmd.analyze(active_gib=True)

    def test_value_error_bool_bandwidth(self):
        with self.assertRaises(ValueError):
            roofline_cmd.analyze(bandwidth_gbs=False)

    def test_value_error_bool_measured_tps(self):
        with self.assertRaises(ValueError):
            roofline_cmd.analyze(measured_tps=True)


class TestRenderText(unittest.TestCase):
    def test_render_text_contains_required_strings(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            bandwidth_gbs=448,
            measured_tps=40,
            acceptance=0.9,
            draft_cost=0.2,
        )
        text = roofline_cmd.render_text(result)
        self.assertIn("what:", text)
        self.assertIn("pros:", text)
        self.assertIn("cons:", text)
        self.assertIn("who it suits:", text)
        self.assertIn("advice only", text)
        self.assertIn("ceiling", text)
        self.assertIn("drafting", text)

    def test_render_text_ceiling_line_present(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            bandwidth_gbs=448,
            measured_tps=40,
        )
        text = roofline_cmd.render_text(result)
        self.assertIn("ceiling:", text)
        self.assertIn("tok/s", text)

    def test_render_text_drafting_verdict_present(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            bandwidth_gbs=448,
            acceptance=0.9,
            draft_cost=0.2,
        )
        text = roofline_cmd.render_text(result)
        self.assertIn("drafting:", text)


class TestRenderJson(unittest.TestCase):
    def test_render_json_round_trips(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            bandwidth_gbs=448,
            measured_tps=40,
        )
        json_str = roofline_cmd.render_json(result)
        parsed = json.loads(json_str)
        self.assertIsInstance(parsed, dict)
        self.assertIn("lay", parsed)
        self.assertEqual(
            set(parsed["lay"].keys()), {"what", "pros", "cons", "who"}
        )

    def test_render_json_lay_has_exact_four_keys(self):
        result = roofline_cmd.analyze(
            active_gib=2.0,
            bandwidth_gbs=448,
        )
        parsed = json.loads(roofline_cmd.render_json(result))
        self.assertEqual(set(parsed["lay"].keys()), {"what", "pros", "cons", "who"})


class TestCli(unittest.TestCase):
    def test_roofline_basic(self):
        argv = ["roofline", "--active-gib", "2", "--bandwidth-gbs", "448", "--measured-tps", "40"]
        buf = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        self.assertEqual(code, 0)
        output = buf.getvalue()
        self.assertIn("ceiling", output)
        self.assertIn("fraction reached", output)

    def test_roofline_json_flag(self):
        argv = ["roofline", "--active-gib", "2", "--bandwidth-gbs", "448", "--measured-tps", "40", "--json"]
        buf = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        self.assertEqual(code, 0)
        output = buf.getvalue()
        parsed = json.loads(output)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(set(parsed["lay"].keys()), {"what", "pros", "cons", "who"})

    def test_roofline_no_numbers(self):
        argv = ["roofline"]
        buf = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        self.assertEqual(code, 0)
        output = buf.getvalue()
        self.assertIn("--bandwidth-gbs", output)

    def test_roofline_acceptance_only_exits_2(self):
        argv = ["roofline", "--acceptance", "0.9"]
        buf = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        self.assertEqual(code, 2)
        self.assertTrue(len(err.getvalue()) > 0)

    def test_roofline_negative_active_gib_exits_2(self):
        argv = ["roofline", "--active-gib", "-1", "--bandwidth-gbs", "448"]
        buf = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
