"""The qwen4 offload plan must not print an estimated speed above the
measured range (about 46 tok/s decode on this machine), and must label
measured speeds as measured. Record: SPEED-BAR-RESULT-20261217.md."""
import os
import unittest

from saint_observer import autofit

GGUF = "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"
MEASURED_RANGE = 46.0


class TestQwen4MeasuredSpeed(unittest.TestCase):
    def test_qwen4_plan_is_measured_not_estimated_over_range(self):
        if not os.path.isfile(GGUF):
            self.skipTest("qwen4 GGUF not present")
        facts = autofit.model_facts_from_gguf(GGUF)
        plan = autofit.plan(facts, 16384.0, 14.0)
        lines = autofit.render_plan(plan, technical=False)
        speed_lines = [l for l in lines if "tok/s" in l]
        self.assertTrue(speed_lines, "plan printed no speed")
        for line in speed_lines:
            import re
            if "estimated" in line and "not estimated" not in line:
                # estimated speed must not exceed the measured range
                match = re.search(r"about ([0-9]+(?:\.[0-9]+)?) tok/s", line)
                self.assertIsNotNone(match, line)
                self.assertLessEqual(float(match.group(1)), MEASURED_RANGE, line)
            else:
                self.assertIn("measured", line, line)
        # qwen4 carries a measured record, so the plan must carry it
        ms = plan.get("measured_speed")
        self.assertIsNotNone(ms)
        self.assertLessEqual(ms["tps"], MEASURED_RANGE)
        self.assertIn("SPEED-BAR-RESULT", ms["source"])

    def test_non_qwen_models_keep_estimates(self):
        # a model without a measured record keeps its estimate,
        # not a fake number
        import tempfile
        facts = {
            "name": "fake-model.gguf",
            "path": "/models/fake-model.gguf",
            "file_bytes": 1000,
            "other_bytes": 1000,
            "layers": [{"index": 0, "expert_bytes": 1000, "passes": 1}],
            "looped": False,
            "loop": {"start": None, "end": None, "count": None},
            "kv": {"layers": 1, "kv_heads": 2, "head_dim": 128},
        }
        plan = autofit.plan(facts, 16384.0, 14.0)
        self.assertIsNone(plan.get("measured_speed"))


if __name__ == "__main__":
    unittest.main()
