"""Read-only cost-model CLI tests."""
import io
import json
import os
import tempfile
import types
import unittest

from saint_observer import cli, cost_model_cli, oslayer


def _inputs():
    return {
        "decode": {
            "dense_bytes": 1000,
            "expert_bytes_active": 2000,
            "gpu_expert_share": 0.5,
            "ram_hit_rate": 0.5,
            "gpu_bw": 1000000,
            "ram_bw": 500000,
            "disk_bw": 100000,
            "overlap": 0.0,
        },
        "draft_length": {
            "acceptance": [0.8, 0.6],
            "step_cost": [1.0, 1.2, 1.5],
        },
        "rank": {
            "candidates": [
                {"name": "slow", "predicted_tps": 10},
                {"name": "fast", "predicted_tps": 20},
                {"name": "skip", "predicted_tps": None},
            ]
        },
    }


class CostModelCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="saint-cost-model-", dir=os.environ.get("TMPDIR"))
        print("PERSISTENT_COST_MODEL_TEMP_PATH=%s" % self.tmp, file=__import__("sys").stderr)

    def _write(self, data):
        path = os.path.join(self.tmp, "inputs.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        return path

    def test_missing_inputs_exit_2_with_os_notes(self):
        err = io.StringIO()
        out = io.StringIO()
        rc = cost_model_cli.cmd_cost_model(
            types.SimpleNamespace(inputs=None, json=False),
            sensor={"os": "linux"}, out=out, err=err)
        self.assertEqual(rc, 2)
        self.assertIn("Inputs needed", err.getvalue())
        self.assertIn("Linux", err.getvalue())
        self.assertEqual(out.getvalue(), "")

    def test_unknown_os_uses_exact_phrase(self):
        text = cost_model_cli.os_explanation({"os": "unknown"})
        self.assertIn(oslayer.UNKNOWN_PHRASE, text)
        self.assertIn("Windows", text)
        self.assertIn("macOS", text)

    def test_success_reports_estimate_not_measured_speedup(self):
        path = self._write(_inputs())
        out = io.StringIO()
        err = io.StringIO()
        rc = cost_model_cli.cmd_cost_model(
            types.SimpleNamespace(inputs=path, json=False),
            sensor={"os": "linux"}, out=out, err=err)
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("estimate, not a measured speedup", text)
        self.assertIn("Estimated decode seconds per token:", text)
        self.assertIn("Best draft length k:", text)
        self.assertIn("fast:", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_unknown_os_does_not_recommend(self):
        path = self._write(_inputs())
        out = io.StringIO()
        rc = cost_model_cli.cmd_cost_model(
            types.SimpleNamespace(inputs=path, json=False),
            sensor={"os": "unknown"}, out=out, err=io.StringIO())
        self.assertEqual(rc, 0)
        self.assertIn(oslayer.UNKNOWN_PHRASE, out.getvalue())
        self.assertIn("will not recommend", out.getvalue())

    def test_bad_file_exits_2(self):
        err = io.StringIO()
        rc = cost_model_cli.cmd_cost_model(
            types.SimpleNamespace(inputs=os.path.join(self.tmp, "missing.json"), json=False),
            sensor={"os": "windows"}, out=io.StringIO(), err=err)
        self.assertEqual(rc, 2)
        self.assertIn("Windows", err.getvalue())

    def test_help_has_examples(self):
        out = io.StringIO()
        with self.assertRaises(SystemExit) as caught:
            cli.main(["cost-model", "--help"])
        self.assertEqual(caught.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
