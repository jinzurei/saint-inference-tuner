import json
import os
from pathlib import Path
import tempfile
import unittest

from saint_observer.profile_slow import build_report, render_text


ROOT = Path(__file__).resolve().parents[1]
REAL_NVFP4_SUMMARY = Path(
    "bench/speedup-p25-20261211/sb-nvfp4-ncm14/summary.json"
)


def new_temp_bench():
    parent = os.environ.get("TMPDIR")
    root = Path(tempfile.mkdtemp(prefix="saint-profile-slow-", dir=parent))
    bench = root / "bench"
    bench.mkdir()
    return bench


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class ProfileSlowTests(unittest.TestCase):
    def test_reads_fixture_summaries_and_names_each_measurement_file(self):
        bench = new_temp_bench()
        write_json(bench / "speedup-p25-fixture/nvfp4-moe/summary.json", {
            "decode_tps_median_all": 41.25,
        })
        write_json(bench / "spec-sweep-fixture/draft-mtp/summary.json", {
            "label": "draft-mtp",
            "decode_tps_median_all": 27.5,
        })
        write_json(bench / "saint-spec-check-fixture/result.json", {
            "modes": {
                "fixed-k0": {"decode_tps_median": 19.5},
                "fixed-k3": {"decode_tps_median": 16.25},
            },
        })

        report = build_report(bench)
        nvfp4 = report["nvfp4_moe_decode"]["measurements"]
        spec = report["speculative_path"]["measurements"]
        self.assertEqual([(m["metric"], m["value"], m["source"]) for m in nvfp4], [
            ("decode_tps_median_all", 41.25, "bench/speedup-p25-fixture/nvfp4-moe/summary.json"),
        ])
        self.assertEqual(
            {(m["metric"], m["value"], m["source"]) for m in spec},
            {
                ("decode_tps_median_all", 27.5, "bench/spec-sweep-fixture/draft-mtp/summary.json"),
                ("modes.fixed-k0.decode_tps_median", 19.5,
                 "bench/saint-spec-check-fixture/result.json"),
                ("modes.fixed-k3.decode_tps_median", 16.25,
                 "bench/saint-spec-check-fixture/result.json"),
            },
        )
        text = render_text(report)
        self.assertIn("NVFP4 MoE decode", text)
        self.assertIn("Speculative path", text)
        self.assertIn("not kernel timings", text)
        self.assertIn("no new profile was run", text)

    def test_reports_unmeasured_topics_without_estimates(self):
        report = build_report(new_temp_bench())
        text = render_text(report)
        self.assertEqual(report["nvfp4_moe_decode"]["status"], "not measured")
        self.assertEqual(report["speculative_path"]["status"], "not measured")
        self.assertIn("Not measured in the existing bench files.", text)
        self.assertNotIn("tokens/s (bench/", text)

    def test_real_nvfp4_measurement_matches_its_summary_file(self):
        summary_path = ROOT / REAL_NVFP4_SUMMARY
        with summary_path.open(encoding="utf-8") as measurement_file:
            source_data = json.load(measurement_file)
        expected = source_data["decode_tps_median_all"]

        report = build_report(ROOT / "bench")
        matching = [
            measurement for measurement in report["nvfp4_moe_decode"]["measurements"]
            if measurement["source"] == REAL_NVFP4_SUMMARY.as_posix()
            and measurement["metric"] == "decode_tps_median_all"
        ]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0]["value"], expected)


if __name__ == "__main__":
    unittest.main()
