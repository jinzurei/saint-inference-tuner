import importlib.util
import os
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(
    ROOT, "bench", "campaigns", "p32-cliff-acceptance-20261215-153252", "flatten_crexp.py"
)
SPEC = importlib.util.spec_from_file_location("flatten_crexp", SCRIPT)
flatten_crexp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(flatten_crexp)


class FlattenRecordedFieldsTests(unittest.TestCase):
    def test_preserves_host_snapshot_counters_verbatim(self):
        host_before = {
            "zram_memused_B": 1_599_516_672,
            "Cached_kB": 10_380_432,
            "MemAvailable_kB": 2_500_000,
            "pgmajfault": 17,
            "pswpout": 23,
            "srv_majflt": 4,
        }
        sample = flatten_crexp.flatten_record({
            "t": 12.5,
            "ttft_s": 1.25,
            "label": "session-a",
            "host_before": host_before,
        })

        self.assertEqual(sample["host_before"], host_before)
        self.assertEqual(sample["zram_used_bytes"], host_before["zram_memused_B"])
        self.assertEqual(sample["page_cache_bytes"], host_before["Cached_kB"] * 1024)
        self.assertEqual(sample["ts"], 12.5)
        self.assertEqual(sample["ttft_s"], 1.25)

    def test_rejects_records_without_required_memory_snapshot(self):
        self.assertIsNone(flatten_crexp.flatten_record({"host_before": None}))
        self.assertIsNone(flatten_crexp.flatten_record({
            "host_before": {"zram_memused_B": 1}
        }))


if __name__ == "__main__":
    unittest.main(verbosity=2)
