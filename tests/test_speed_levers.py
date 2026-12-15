"""Tests for the advice-only speed-levers report and command."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

from saint_observer import cli, oslayer
from saint_observer.speed_levers import (
    LABEL_CHANGES,
    build_report,
    render_text,
)


ROOT = Path(__file__).resolve().parents[1]


def new_bench():
    parent = os.environ.get("TMPDIR")
    root = Path(tempfile.mkdtemp(prefix="saint-speed-levers-", dir=parent))
    bench = root / "bench"
    bench.mkdir()
    return bench


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


class _Result:
    returncode = 0
    stdout = "NVIDIA GeForce RTX 5060 Ti\n"
    stderr = ""


def sensor(os_name, arch="x86_64", nvidia=True):
    platform_system = {"linux": "Linux", "windows": "Windows",
                       "macos": "Darwin", "unknown": "Plan9"}[os_name]
    def which(name):
        return "/usr/bin/nvidia-smi" if (name == "nvidia-smi" and nvidia) else None

    return oslayer.detect(platform_system=platform_system, machine=arch, env={},
                          which=which, read_text=lambda path: None,
                          run=lambda argv: _Result())


class SpeedLeversFixtureTests(unittest.TestCase):
    def test_lists_four_plain_language_levers_and_labels_output_changes(self):
        bench = new_bench()
        write_json(bench / "basalt-pack-fixture/stq275/summary.json", {
            "label": "stq275", "decode_tps_median_all": 333.25,
        })
        write_json(bench / "spec-sweep-fixture/draft-dflash2-n4/summary.json", {
            "label": "draft-dflash2-n4", "decode_tps_median_all": 41.5,
            "identity_across_reps": True,
        })
        write_json(bench / "speedup-p25-fixture/ncm14/summary.json", {
            "decode_tps_median_all": 61.25, "prompt_tps_median_long": 900.5,
        })
        write_lines(bench / "speed-sweep-fixture/C2/conc/conc.jsonl", [
            {"streams": 1, "aggregate_tps": 320.5},
            {"streams": 4, "aggregate_tps": 600.5},
        ])

        report = build_report(bench, os_sensor=sensor("linux"))
        self.assertTrue(report["advice_only"])
        self.assertTrue(report["stock_weights_only"])
        self.assertEqual(len(report["levers"]), 4)
        by_id = {item["id"]: item for item in report["levers"]}
        self.assertEqual(set(by_id), {
            "smaller_packs", "more_tokens_per_check",
            "fit_more_vram", "serve_several_requests",
        })
        for item in report["levers"]:
            self.assertTrue(item["what_it_does"])
            self.assertEqual(item["what"], item["what_it_does"])
            self.assertIn("os_note", item)

        packs = by_id["smaller_packs"]
        self.assertTrue(packs["changes_output"])
        self.assertEqual(packs["label"], LABEL_CHANGES)
        self.assertTrue(packs["opt_in"])
        self.assertEqual(packs["status"], "measured")
        self.assertEqual(packs["measurements"][0]["value"], 333.25)
        self.assertEqual(packs["measurements"][0]["source"],
                         "bench/basalt-pack-fixture/stq275/summary.json")

        draft = by_id["more_tokens_per_check"]
        self.assertEqual(draft["measurements"][0]["value"], 41.5)
        self.assertTrue(draft["changes_output"])
        self.assertEqual(draft["label"], LABEL_CHANGES)
        self.assertTrue(draft["opt_in"])

        vram = by_id["fit_more_vram"]
        self.assertFalse(vram["changes_output"])
        self.assertEqual(vram["measurements"][0]["value"], 61.25)
        self.assertEqual(vram["measurements"][0]["long_prefill_tps"], 900.5)
        kv = [option for option in vram["options"] if option["changes_output"]][0]
        self.assertEqual(kv["label"], LABEL_CHANGES)
        self.assertTrue(kv["opt_in"])

        conc = by_id["serve_several_requests"]
        self.assertEqual([row["value"] for row in conc["measurements"]], [320.5, 600.5])
        self.assertTrue(conc["changes_output"])
        self.assertEqual(conc["label"], LABEL_CHANGES)
        self.assertTrue(conc["opt_in"])

    def test_empty_bench_says_not_measured_without_estimates(self):
        bench = new_bench()
        report = build_report(bench, os_sensor=sensor("linux"))
        for item in report["levers"]:
            self.assertEqual(item["status"], "not measured")
            self.assertEqual(item["measurements"], [])
            self.assertEqual(item["recorded_findings"], [])
        text = render_text(report)
        self.assertEqual(text.count("Matching bench files: not measured in the existing bench files."), 4)
        self.assertNotIn("tokens/s (", text)

    def test_recorded_findings_are_separate_and_stock_only(self):
        report = build_report(os_sensor=sensor("linux"))
        by_id = {item["id"]: item for item in report["levers"]}
        packs = by_id["smaller_packs"]
        self.assertEqual(packs["status"], "not measured")
        values = {item["value"] for item in packs["recorded_findings"]}
        self.assertIn(322.5, values)
        self.assertIn(325.7, values)
        self.assertTrue(all(item["matching_bench_file"] is False for item in packs["recorded_findings"]))
        self.assertNotIn("swift-qwen4-35b-a3b-nvfp4", json.dumps(packs).lower())
        self.assertTrue(all(item["stock_weights"] for item in packs["recorded_findings"]))
        conc = by_id["serve_several_requests"]
        self.assertEqual(conc["recorded_findings"][0]["value"], 608.7)
        self.assertEqual(conc["recorded_findings"][0]["per_stream_tps"],
                         {"1": 322.1, "2": 446.4, "4": 608.7})
        self.assertEqual(conc["recorded_findings"][0]["single_chat_tps_at_4_streams"], 155.0)
        draft = by_id["more_tokens_per_check"]
        sources = [item["source"] for item in draft["measurements"]]
        self.assertIn("bench/spec-sweep-20261210-p4/draft-dflash2-n3/summary.json", sources)
        vram = by_id["fit_more_vram"]
        vram_sources = [item["source"] for item in vram["measurements"]]
        self.assertIn("bench/speedup-p23-20261211/ikd-ncm14-kvq8/summary.json", vram_sources)


class SpeedLeversOsTests(unittest.TestCase):
    def test_simulated_platforms_explain_each_lever(self):
        bench = new_bench()
        for name in ("linux", "windows", "macos", "unknown"):
            report = build_report(bench, os_sensor=sensor(name, arch="arm64" if name == "macos" else "x86_64",
                                                           nvidia=(name in ("linux", "windows"))))
            joined = "\n".join(lever["os_note"] for lever in report["levers"])
            self.assertIn("Linux:", joined)
            self.assertIn("Windows:", joined)
            self.assertIn("macOS:", joined)
            self.assertIn("simulated platforms only", report["simulated_os_note"])
            if name == "unknown":
                for lever in report["levers"]:
                    self.assertIn("could not confirm support", lever["os_note"])
                    self.assertIn("will not recommend", lever["os_note"])
                    self.assertFalse(lever["recommended_here"])
                    self.assertEqual(lever["os_status"], "could not confirm")
            else:
                self.assertTrue(any(lever["recommended_here"] for lever in report["levers"]))
            text = render_text(report)
            self.assertNotIn("\u2014", text)
            self.assertNotIn("\u2013", text)

    def test_cli_json_has_four_levers_and_safe_flags(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["speed-levers", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(len(data["levers"]), 4)
        self.assertTrue(data["starts_nothing"])
        self.assertTrue(data["changes_no_engine_setting"])
        self.assertIn("Changes no engine setting without your explicit approval each time; every change is logged and reversible.",
                      data["safety"])


if __name__ == "__main__":
    unittest.main()
