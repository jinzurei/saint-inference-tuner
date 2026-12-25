"""The qwen4 autofit plan must not recommend a placement that fails to load
on this card (RTX 5060 Ti, 16 GB, llama.cpp b12977), and must not under-count
VRAM against the measured loads.

Measured: --n-cpu-moe 9-13 failed to load (GPU out of memory); 14 loaded;
--n-cpu-moe 22 loaded at 11946 MiB; --n-cpu-moe 32 loaded at 7362 MiB,
at -c 8192."""
import os
import unittest

from saint_observer import autofit

GGUF = "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"
MEASURED = {22: 11946.0, 32: 7362.0}


class TestQwen4Vram(unittest.TestCase):
    def test_qwen4_plan_recommends_cpu_moe_at_least_14(self):
        if not os.path.isfile(GGUF):
            self.skipTest("qwen4 GGUF not present")
        facts = autofit.model_facts_from_gguf(GGUF)
        plan = autofit.plan(facts, 16384.0, 14.0)
        top = plan["top"]
        n = top["spec"].get("n_cpu_moe")
        cpu = len(top["cpu_layers"])
        self.assertGreaterEqual(
            n if n is not None else cpu, 14,
            "plan must not recommend an --n-cpu-moe below 14")
        for cand in plan.get("candidates", []):
            c_n = cand["spec"].get("n_cpu_moe")
            self.assertGreaterEqual(
                c_n if c_n is not None else len(cand["cpu_layers"]), 14)

    def test_vram_estimate_not_below_measured_usage(self):
        if not os.path.isfile(GGUF):
            self.skipTest("qwen4 GGUF not present")
        facts = autofit.model_facts_from_gguf(GGUF)
        layers = facts["layers"]
        gpu_other = max(0.0, float(facts["other_bytes"])
                        - float(facts.get("host_table_bytes") or 0.0))
        ctx = 8192
        for n_cpu, measured in MEASURED.items():
            gpu_bytes = sum(l["expert_bytes"] for l in layers[n_cpu:])
            est = autofit.vram_need_mib(
                dict(facts, other_bytes=gpu_other), gpu_bytes, "f16", ctx,
                batch=None)
            self.assertGreaterEqual(
                est, measured,
                "estimate for --n-cpu-moe %d (%.0f MiB) is below the "
                "measured usage %.0f MiB at -c 8192" % (n_cpu, est, measured))

    def test_estimate_over_usable_vram_for_9_to_13(self):
        if not os.path.isfile(GGUF):
            self.skipTest("qwen4 GGUF not present")
        facts = autofit.model_facts_from_gguf(GGUF)
        layers = facts["layers"]
        gpu_other = max(0.0, float(facts["other_bytes"])
                        - float(facts.get("host_table_bytes") or 0.0))
        usable = 16384.0 - autofit.VRAM_SLACK_MIB
        for n_cpu in range(9, 14):
            gpu_bytes = sum(l["expert_bytes"] for l in layers[n_cpu:])
            est = autofit.vram_need_mib(
                dict(facts, other_bytes=gpu_other), gpu_bytes, "f16",
                8192, batch=None)
            self.assertGreater(
                est, usable,
                "estimate for --n-cpu-moe %d (%.0f MiB) must be above the "
                "usable VRAM (%.0f MiB), matching the measured OOM"
                % (n_cpu, est, usable))

    def test_qwen4_plan_fits_below_vram_total(self):
        if not os.path.isfile(GGUF):
            self.skipTest("qwen4 GGUF not present")
        facts = autofit.model_facts_from_gguf(GGUF)
        plan = autofit.plan(facts, 16384.0, 14.0)
        top = plan["top"]
        self.assertLess(top["vram_mib"], 16384.0,
                        "top recommendation must fit under the card's total")


if __name__ == "__main__":
    unittest.main()
