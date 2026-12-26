import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from saint_observer.cache_hillclimb import evaluate  # noqa: E402


def turn(key="a", kind="cold", ms=10, **fields):
    row = dict(id=key, kind=kind, tokens=[0, 123456], ttft_ms=ms,
               prompt_tokens=100, cached_tokens=0)
    row.update(fields)
    return row


def trial(base, **others):
    return {"baseline": "stock", "runs": {"stock": base, **others}}


class CacheHillclimb(unittest.TestCase):
    def test_paired_by_id_and_breakdown_by_kind(self):
        base = [turn("a"), turn("b", "append"), turn("c", "append")]
        warm = [turn("a", ms=11),
                turn("b", "append", 2, cached_tokens=88), turn("c", "append", 1.5, cached_tokens=91)]
        result = evaluate(trial(base, warm=warm))
        self.assertEqual(result["winner"], "warm")
        score = result["candidates"]["warm"]
        self.assertEqual(score["matched"], 3)
        self.assertIsNone(score["first_divergence"])
        self.assertEqual(score["total_ttft_ms"], 14.5)
        self.assertEqual(score["cached_tokens"], 179)
        self.assertEqual(score["by_kind"]["append"], dict(
            turns=2, total_ttft_ms=3.5, prompt_tokens=200, cached_tokens=179))
        self.assertEqual(score["by_kind"]["cold"]["total_ttft_ms"], 11)

    def test_faster_divergent_or_truncated_runs_cannot_win(self):
        base = [turn("z", "branch"), turn("a", "edit")]
        fast = [turn("z", "branch", 2, tokens=[0]), turn("a", "edit", 1, tokens=[1])]
        report = evaluate(trial(base, fast=fast, tied=base))
        self.assertEqual(report["winner"], "stock")
        score = report["candidates"]["fast"]
        self.assertFalse(score["eligible"])
        self.assertEqual(score["total_ttft_ms"], 3)
        self.assertEqual(score["first_divergence"], {"id": "z", "index": 1})
        self.assertEqual(score["matched"], 0)

    def test_tool_turns_require_success(self):
        good = [turn(kind="tool", tool_ok=True)]
        for bad in ([turn(kind="tool", ms=1)], [turn(kind="tool", ms=1, tool_ok=False)]):
            report = evaluate(trial(good, fast=bad))
            self.assertEqual(report["winner"], "stock")
            self.assertEqual(report["candidates"]["fast"]["failed_tools"], ["a"])
            with self.assertRaisesRegex(ValueError, "baseline"):
                evaluate(trial(bad, good=good))

    def test_branch_cannot_skip_baseline_tool_check(self):
        good = [turn(kind="branch", tool_ok=True)]
        fast = [turn(kind="branch", ms=1)]
        report = evaluate(trial(good, fast=fast))
        self.assertEqual(report["winner"], "stock")
        self.assertEqual(report["candidates"]["fast"]["failed_tools"], ["a"])

    def test_warm_hit_cannot_substitute_for_a_cold_measurement(self):
        with self.assertRaisesRegex(ValueError, "cold"):
            evaluate(trial([turn()], fast=[turn(ms=1, cached_tokens=90)]))

    def test_equal_totals_and_private_fields(self):
        base = [turn(kind="repeat", text="PRIVATE")]
        report = evaluate(trial(base, aaa=base))
        self.assertEqual(report["winner"], "stock")
        faster = [turn(kind="repeat", ms=1, cached_tokens=100)]
        report = evaluate(trial(base, z=faster, b=faster))
        self.assertEqual(report["winner"], "b")
        wire = json.dumps(report, allow_nan=False)
        self.assertNotIn("PRIVATE", wire)
        self.assertNotIn("123456", wire)

    def test_reordered_turns_change_cache_history(self):
        base = [turn(), turn("b", "append")]
        with self.assertRaisesRegex(ValueError, "order"):
            evaluate(trial(base, reordered=base[::-1]))

    def test_unpaired_turns_are_invalid(self):
        for rows in ([], [turn(), turn()], [turn("b")], [turn(), turn("b")],
                     [turn(kind="append")], [turn(prompt_tokens=99)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate(trial([turn()], fast=rows))

    def test_invalid_evidence(self):
        bad = {
            "tokens": [None, [], [True], [-1], [1.0], "text"],
            "ttft_ms": [0, -1, True, float("nan"), float("inf"), 10**400],
            "prompt_tokens": [0, False, -1, 1.5],
            "cached_tokens": [True, 0.5, -1, 101],
            "tool_ok": [0, "yes", None],
            "kind": ["other", None],
            "id": [None, "", " "],
        }
        for key, values in bad.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    evaluate(trial([turn()], fast=[turn(**{key: value})]))
        with self.assertRaises(ValueError):
            evaluate(trial([turn(tokens=[])], fast=[turn()]))


if __name__ == "__main__":
    unittest.main()


class CacheReplayExtensions(unittest.TestCase):
    def test_ttft_seconds_fields_are_accepted(self):
        base = [turn()]
        base[0].pop("ttft_ms")
        base[0]["ttft_s"] = 0.010
        fast = [turn(ms=5)]
        fast[0].pop("ttft_ms")
        fast[0]["ttft"] = 0.005
        result = evaluate(trial(base, fast=fast))
        self.assertEqual(result["winner"], "fast")
        self.assertAlmostEqual(result["candidates"]["fast"]["total_ttft_ms"], 5.0)

    def test_repeated_ttft_uses_median_and_marks_noise(self):
        base = [turn(ms=[10, 12, 11])]
        fast = [turn(ms=[9, 13, 10])]
        result = evaluate(trial(base, fast=fast))
        self.assertGreater(result["candidates"]["stock"]["ttft_spread_ms"], 0)
        self.assertTrue(result["within_noise"])

    def test_memory_cap_rejects_higher_peak(self):
        base = [turn(peak_gb=20)]
        fast = [turn(ms=1, peak_gb=33)]
        result = evaluate(trial(base, fast=fast), memory_cap_gb=32)
        self.assertFalse(result["candidates"]["fast"]["eligible"])
        self.assertTrue(result["candidates"]["fast"]["over_memory_cap"])
        self.assertEqual(result["winner"], "stock")

    def test_text_like_names_warn_and_counts_are_reported(self):
        data = {"baseline": "stock run", "runs": {
            "stock run": [turn(key="turn one")],
            "fast": [turn(key="turn one", ms=4)],
        }}
        result = evaluate(data)
        self.assertTrue(result["warnings"])
        self.assertTrue(result["names_and_ids_echoed"])
        self.assertTrue(result["greedy_assumed"])
        self.assertEqual(result["candidates"]["fast"]["generated_tokens"], 2)
