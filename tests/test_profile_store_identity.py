import os
import tempfile
import unittest

from saint_observer import profile_store as ps

MACHINE = {"gpu_name": "RTX 5060 Ti", "vram_mb": 16311, "driver": "x", "power_limit_w": 180,
           "cpu_model": "Ryzen 7 9700X", "cpu_cores": 16, "ram_mb": 14000}
MODEL = {"id": "064e8f1c", "architecture": "qwen4exp", "loop_count": None, "quant": "Q4_K_M", "context": 8192}
ENGINE = {"name": "llama-server", "build": "b12977"}


class WinnerSkipsFailedIdentity(unittest.TestCase):
    def setUp(self):
        self.store = ps.ProfileStore(os.path.join(tempfile.mkdtemp(prefix="saint-ps-id-"), "p.jsonl"))
        self.key = ps.make_key(MACHINE, MODEL, ENGINE, "struct/code")

    def test_faster_entry_that_changed_output_never_wins(self):
        self.store.add(self.key, {"kv": "f16"}, 300, 40, 5, "measured", {"identical": True}, timestamp=1)
        self.store.add(self.key, {"kv": "q8_0"}, 320, 55, 5, "measured", {"identical": False}, timestamp=2)
        self.assertEqual(self.store.best(self.key)["knobs"], {"kv": "f16"})

    def test_bool_identity_false_is_skipped_even_at_higher_rigor(self):
        self.store.add(self.key, {"a": 1}, 300, 40, 5, "quick", True, timestamp=1)
        self.store.add(self.key, {"a": 2}, 300, 60, 9, "patient", False, timestamp=2)
        self.assertEqual(self.store.best(self.key)["knobs"], {"a": 1})

    def test_no_passing_entry_means_no_winner(self):
        self.store.add(self.key, {"a": 2}, 300, 60, 9, "measured", {"identical": False}, timestamp=2)
        self.assertIsNone(self.store.best(self.key))

    def test_borrowing_ignores_keys_with_only_failed_entries(self):
        other = dict(MACHINE, gpu_name="RTX 5070 Ti Laptop", vram_mb=12227)
        k_fail = ps.make_key(other, MODEL, ENGINE, "struct/code")
        self.store.add(k_fail, {"a": 9}, 300, 90, 5, "measured", {"identical": False}, timestamp=3)
        far = dict(MACHINE, gpu_name="RTX 3090", vram_mb=24576, cpu_model="other")
        k_ok = ps.make_key(far, MODEL, ENGINE, "struct/code")
        self.store.add(k_ok, {"a": 1}, 300, 30, 5, "measured", True, timestamp=4)
        w = self.store.best(self.key)
        self.assertTrue(w["borrowed"])
        self.assertEqual(w["knobs"], {"a": 1})


if __name__ == "__main__":
    unittest.main()
