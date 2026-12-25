import hashlib
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from saint_observer import profile_store as ps

GPU_CSV = "NVIDIA GeForce RTX 4090, 24564 MiB, 560.35.03, 450.00 W\n"
CPUINFO = ("processor\t: 0\nmodel name\t: AMD Ryzen 9 7950X 16-Core Processor\n\n"
           "processor\t: 1\nmodel name\t: AMD Ryzen 9 7950X 16-Core Processor\n")
MEMINFO = "MemTotal:       66000000 kB\nMemFree:        1000000 kB\n"


def fp(gpu=GPU_CSV):
    return ps.machine_fingerprint(gpu_reader=lambda: gpu,
                                  cpu_reader=lambda: CPUINFO,
                                  mem_reader=lambda: MEMINFO)


def key(machine=None, model_id="sha256:abc", engine=None, workload="conv", **model):
    m = {"id": model_id, "architecture": "qwen3", "loops": 0, "quant": "Q4_K_M", "context": 8192}
    m.update(model)
    e = engine or {"name": "llama-server", "build": "b1234"}
    return ps.make_key(machine if machine is not None else fp(), m, e, workload)


class FingerprintTests(unittest.TestCase):
    def test_parses_all_readers(self):
        f = fp()
        self.assertEqual(f["gpu"]["name"], "NVIDIA GeForce RTX 4090")
        self.assertEqual(f["gpu"]["vram_mb"], 24564)
        self.assertEqual(f["gpu"]["driver"], "560.35.03")
        self.assertEqual(f["gpu"]["power_limit_w"], 450.0)
        self.assertEqual(f["gpu"]["count"], 1)
        self.assertTrue(f["gpu"]["available"])
        self.assertEqual(f["cpu"], {"model": "AMD Ryzen 9 7950X 16-Core Processor", "cores": 2})
        self.assertEqual(f["ram_mb"], int(66000000 / 1024))

    def test_missing_gpu_is_skipped_cleanly(self):
        f = fp(gpu=None)
        self.assertFalse(f["gpu"]["available"])
        self.assertIsNone(f["gpu"]["name"])
        self.assertEqual(f["cpu"]["cores"], 2)

    def test_missing_cpu_and_mem_give_none_fields(self):
        f = ps.machine_fingerprint(gpu_reader=lambda: None,
                                   cpu_reader=lambda: None,
                                   mem_reader=lambda: None)
        self.assertEqual(f["cpu"], {"model": None, "cores": None})
        self.assertIsNone(f["ram_mb"])

    def test_fingerprint_id_is_stable(self):
        self.assertEqual(ps.fingerprint_id(fp()), ps.fingerprint_id(fp()))


class KeyTests(unittest.TestCase):
    def test_hash_is_stable_and_readable_parts_kept(self):
        k1, k2 = key(), key()
        self.assertEqual(k1["hash"], k2["hash"])
        self.assertEqual(k1["model"]["quant"], "Q4_K_M")
        self.assertEqual(k1["engine"], {"name": "llama-server", "build": "b1234"})
        self.assertEqual(k1["workload"], "conv")
        self.assertIn("gpu_name", k1["machine"])

    def test_hash_changes_with_any_part(self):
        base = key()["hash"]
        self.assertNotEqual(base, key(quant="IQ2_XXS")["hash"])
        self.assertNotEqual(base, key(model_id="sha256:other")["hash"])
        self.assertNotEqual(base, key(engine={"name": "llama-server", "build": "b9999"})["hash"])
        self.assertNotEqual(base, key(workload="prose")["hash"])

    def test_workload_classes_and_long_context_buckets(self):
        for w in ps.WORKLOAD_CLASSES:
            key(workload=w)
        key(workload=ps.long_context_bucket(20000))
        self.assertEqual(ps.long_context_bucket(4000), "long-context:4k")
        self.assertEqual(ps.long_context_bucket(16000), "long-context:16k")
        self.assertEqual(ps.long_context_bucket(20000), "long-context:64k")
        self.assertEqual(ps.long_context_bucket(10 ** 6), "long-context:64k+")
        with self.assertRaises(ValueError):
            key(workload="not-a-class")

    def test_model_id_and_engine_name_are_required(self):
        with self.assertRaises(ValueError):
            key(model_id="")
        with self.assertRaises(ValueError):
            key(engine={"build": "b1"})

    def test_sha256_file(self):
        d = tempfile.mkdtemp(prefix="saint-ps-")
        p = os.path.join(d, "model.bin")
        data = b"weights" * 1000
        with open(p, "wb") as f:
            f.write(data)
        self.assertEqual(ps.sha256_file(p), hashlib.sha256(data).hexdigest())


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="saint-ps-")
        self.path = os.path.join(self.dir, "profiles.jsonl")
        self.store = ps.ProfileStore(self.path)

    def add(self, k=None, decode=50.0, rigor="quick", ts=1.0, **kw):
        return self.store.add(k or key(), {"n_gpu_layers": 99}, 100.0, decode,
                              kw.pop("samples", 5), rigor, True, timestamp=ts, **kw)

    def test_roundtrip_and_append_only_growth(self):
        e1 = self.add()
        with open(self.path) as f:
            first_line = f.read()
        e2 = self.add(ts=2.0)
        with open(self.path) as f:
            text = f.read()
        self.assertTrue(text.startswith(first_line))
        self.assertEqual([e["ts"] for e in self.store.entries()], [1.0, 2.0])
        self.assertEqual(self.store.entries()[0]["knobs"], e1["knobs"])
        self.assertEqual(len(self.store.keys()), 1)

    def test_missing_file_reads_as_empty(self):
        self.assertEqual(self.store.entries(), [])
        self.assertIsNone(self.store.best(key()))

    def test_append_only_opens_with_mode_a(self):
        with mock.patch("saint_observer.profile_store.open", create=True) as op:
            self.add()
        self.assertEqual(op.call_args[0][1], "a")

    def test_torn_final_line_is_ignored_not_rewritten(self):
        self.add()
        with open(self.path, "a") as f:
            f.write('{"key":')
        self.assertEqual(len(self.store.entries()), 1)
        with open(self.path) as f:
            self.assertTrue(f.read().endswith('{"key":'))

    def test_malformed_middle_line_raises(self):
        self.add(ts=1.0)
        with open(self.path, "a") as f:
            f.write("not json\n")
        self.add(ts=2.0)
        with self.assertRaises(ValueError):
            self.store.entries()

    def test_entry_validation(self):
        with self.assertRaises(ValueError):
            self.add(rigor="guess")
        with self.assertRaises(ValueError):
            self.store.add(key(), {}, 1.0, 2.0, 0, "quick", True)
        with self.assertRaises(ValueError):
            ps.build_entry(key(), {}, {"value": 5, "lower": 9, "upper": 1}, 2.0, 1, "quick", True)
        e = self.add(decode={"value": 5.0, "lower": 4.0, "upper": 6.0})
        self.assertEqual(e["decode_tps"]["lower"], 4.0)


class BestTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="saint-ps-")
        self.store = ps.ProfileStore(os.path.join(self.dir, "profiles.jsonl"))
        self.key = key()

    def test_higher_rigor_wins_over_higher_speed(self):
        self.store.add(self.key, {}, 1.0, 999.0, 3, "quick", True, timestamp=2.0)
        self.store.add(self.key, {}, 1.0, 10.0, 3, "measured", True, timestamp=1.0)
        w = self.store.best(self.key)
        self.assertFalse(w["borrowed"])
        self.assertEqual(w["rigor"], "measured")
        self.assertEqual(w["decode_tps"]["value"], 10.0)

    def test_same_rigor_picks_fastest_then_newest(self):
        self.store.add(self.key, {}, 1.0, 40.0, 3, "measured", True, timestamp=1.0)
        self.store.add(self.key, {}, 1.0, 42.0, 3, "measured", True, timestamp=2.0)
        self.assertEqual(self.store.best(self.key)["decode_tps"]["value"], 42.0)

    def test_best_by_bare_hash(self):
        self.store.add(self.key, {}, 1.0, 40.0, 3, "quick", True)
        self.assertEqual(self.store.best(self.key["hash"])["decode_tps"]["value"], 40.0)

    def test_unknown_key_borrows_nearest_machine(self):
        near_machine = fp()
        far = json.loads(json.dumps(near_machine))
        far["gpu"]["name"] = "Some Other GPU"
        far["cpu"]["model"] = "Other CPU"
        k_near = key(machine=near_machine, model_id="m1", workload="conv")
        k_far = key(machine=far, model_id="m1", workload="conv")
        self.store.add(k_far, {}, 1.0, 60.0, 3, "measured", True)
        self.store.add(k_near, {}, 1.0, 55.0, 3, "measured", True)
        ask = key(model_id="m1", workload="prose")     # unseen machine AND unseen workload
        w = self.store.best(ask)
        self.assertTrue(w["borrowed"])
        self.assertEqual(w["borrowed_from"], k_near["hash"])
        self.assertEqual(w["decode_tps"]["value"], 55.0)

    def test_borrow_prefers_same_workload(self):
        k_conv = key(model_id="m1", workload="conv")
        k_prose = key(model_id="m1", workload="prose")
        self.store.add(k_conv, {}, 1.0, 99.0, 3, "measured", True)
        self.store.add(k_prose, {}, 1.0, 55.0, 3, "measured", True)
        ask = key(machine=fp(gpu=None), model_id="m1", workload="conv")
        self.assertEqual(self.store.best(ask)["borrowed_from"], k_conv["hash"])

    def test_no_borrow_across_models_or_engines(self):
        self.store.add(key(model_id="m1"), {}, 1.0, 50.0, 3, "measured", True)
        self.assertIsNone(self.store.best(key(model_id="m2")))
        self.assertIsNone(self.store.best(
            key(model_id="m1", engine={"name": "llama-server", "build": "other"})))


if __name__ == "__main__":
    unittest.main()
