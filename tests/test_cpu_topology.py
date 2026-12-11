"""Tests for saint_observer.cpu_topology against fake sysfs trees under
tempfile.mkdtemp. Trees are left in place for /tmp to reap; nothing is
deleted.
"""
import os
import tempfile
import unittest

from saint_observer import cpu_topology as ct


def write(root, *parts, text):
    flat = []
    for p in parts:
        flat.extend(p if isinstance(p, tuple) else (p,))
    path = os.path.join(root, *flat)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def add_cpu(root, cpu, siblings=None, capacity=None):
    base = ("sys", "devices", "system", "cpu", "cpu%d" % cpu)
    write(root, *(base + ("online",)), text="1\n")
    if siblings is not None:
        write(root, *(base + ("topology", "thread_siblings_list")),
              text=siblings + "\n")
    if capacity is not None:
        write(root, *(base + ("cpu_capacity",)), text=str(capacity) + "\n")


def add_node(root, node, cpulist):
    write(root, ("sys", "devices", "system", "node", "node%d" % node,
                 "cpulist"), text=cpulist + "\n")


def make_285h():
    """Core Ultra 9 285H look-alike: 6 P (2 threads each) + 8 E + 2 LP E,
    22 logical CPUs on one node."""
    root = tempfile.mkdtemp(prefix="saint-topo-285h-")
    for i in range(12):
        pair = (i // 2) * 2
        add_cpu(root, i, siblings="%d,%d" % (pair, pair + 1))
    for i in range(12, 22):
        add_cpu(root, i, siblings=str(i))
    write(root, ("sys", "devices", "cpu_core", "cpus"), text="0-11\n")
    write(root, ("sys", "devices", "cpu_atom", "cpus"), text="12-21\n")
    add_node(root, 0, "0-21")
    return root


def make_plain8():
    root = tempfile.mkdtemp(prefix="saint-topo-plain8-")
    for i in range(8):
        add_cpu(root, i, siblings=str(i))
    add_node(root, 0, "0-7")
    return root


def make_two_node():
    root = tempfile.mkdtemp(prefix="saint-topo-2node-")
    for i in range(32):
        pair = (i // 2) * 2
        add_cpu(root, i, siblings="%d,%d" % (pair, pair + 1))
    add_node(root, 0, "0-15")
    add_node(root, 1, "16-31")
    return root


class CpulistMath(unittest.TestCase):
    def test_parse_ranges(self):
        self.assertEqual(ct.parse_cpulist("0-5,12-17"),
                         [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17])
        self.assertEqual(ct.parse_cpulist("3"), [3])
        self.assertEqual(ct.parse_cpulist(""), [])

    def test_format_round_trip(self):
        for s in ("0-5,12-17", "0", "0-3", "1,3,5-7"):
            self.assertEqual(ct.format_cpulist(ct.parse_cpulist(s)), s)

    def test_mask_hex(self):
        self.assertEqual(ct.cpu_mask_hex([0, 1, 4]), "0x13")
        with self.assertRaises(ValueError):
            ct.cpu_mask_hex([-1])


class Detect(unittest.TestCase):
    def test_285h_hybrid(self):
        t = ct.detect(root=make_285h())
        self.assertEqual(t["logical_cpus"], 22)
        self.assertEqual(t["physical_cores"], 16)
        self.assertEqual(t["p_cores"], 6)
        self.assertEqual(t["e_cores"], 10)  # 8 E plus 2 LP E land in atom
        self.assertTrue(t["is_hybrid"])
        self.assertEqual(t["source"], "intel_hybrid")
        self.assertEqual(t["numa_nodes"], ["0-21"])

    def test_plain_8_core(self):
        t = ct.detect(root=make_plain8())
        self.assertEqual((t["logical_cpus"], t["physical_cores"]), (8, 8))
        self.assertEqual((t["p_cores"], t["e_cores"]), (8, 0))
        self.assertFalse(t["is_hybrid"])
        self.assertEqual(t["source"], "uniform")

    def test_two_node_server(self):
        t = ct.detect(root=make_two_node())
        self.assertEqual(t["physical_cores"], 16)
        self.assertEqual(len(t["numa_nodes"]), 2)

    def test_cpu_capacity_classification(self):
        root = tempfile.mkdtemp(prefix="saint-topo-cap-")
        for i in range(8):
            add_cpu(root, i, siblings=str(i),
                    capacity=1024 if i < 4 else 512)
        add_node(root, 0, "0-7")
        t = ct.detect(root=root)
        self.assertEqual(t["source"], "cpu_capacity")
        self.assertEqual((t["p_cores"], t["e_cores"]), (4, 4))
        self.assertEqual(t["p_cpus"], [0, 1, 2, 3])

    def test_missing_topology_counts_each_cpu_as_a_core(self):
        root = tempfile.mkdtemp(prefix="saint-topo-notopo-")
        for i in range(4):
            add_cpu(root, i)
        t = ct.detect(root=root)
        self.assertEqual(t["physical_cores"], 4)

    def test_empty_tree(self):
        t = ct.detect(root=tempfile.mkdtemp(prefix="saint-topo-empty-"))
        self.assertEqual(t["physical_cores"], 0)
        self.assertEqual(t["numa_nodes"], [])


class Suggest(unittest.TestCase):
    def test_hybrid_pins_to_p_cores(self):
        s = ct.suggest(ct.detect(root=make_285h()))
        self.assertTrue(s["offered"])
        self.assertEqual(s["threads"], 6)
        self.assertEqual(s["threads_batch"], 6)
        self.assertEqual(s["argv"], ["--threads", "6", "--threads-batch", "6",
                                     "--cpu-range", "0-11",
                                     "--cpu-strict", "1"])
        self.assertIsNone(s["numa"])
        self.assertEqual(s["label"], "output-neutral")

    def test_plain_8_core_threads_only(self):
        s = ct.suggest(ct.detect(root=make_plain8()))
        self.assertEqual(s["argv"], ["--threads", "8", "--threads-batch", "8"])

    def test_numa_only_with_two_or_more_nodes(self):
        s = ct.suggest(ct.detect(root=make_two_node()))
        self.assertEqual(s["numa"], "distribute")
        tail = s["argv"][-2:]
        self.assertEqual(tail, ["--numa", "distribute"])
        one = ct.suggest(ct.detect(root=make_plain8()))
        self.assertNotIn("--numa", one["argv"])

    def test_noncontiguous_p_cpus_fall_back_to_a_mask(self):
        root = tempfile.mkdtemp(prefix="saint-topo-mask-")
        for i in range(6):
            add_cpu(root, i, siblings=str(i))
        write(root, ("sys", "devices", "cpu_core", "cpus"), text="0-1,4-5\n")
        write(root, ("sys", "devices", "cpu_atom", "cpus"), text="2-3\n")
        s = ct.suggest(ct.detect(root=root))
        self.assertIn("--cpu-mask", s["argv"])
        i = s["argv"].index("--cpu-mask")
        self.assertEqual(s["argv"][i + 1], ct.cpu_mask_hex([0, 1, 4, 5]))
        self.assertNotIn("--cpu-range", s["argv"])

    def test_prio_is_opt_in_and_checked(self):
        s = ct.suggest(ct.detect(root=make_plain8()), prio=2)
        self.assertEqual(s["argv"][-2:], ["--prio", "2"])
        for bad in (-1, 4, 1.5, True):
            with self.assertRaises(ValueError):
                ct.suggest(ct.detect(root=make_plain8()), prio=bad)

    def test_empty_tree_declines(self):
        s = ct.suggest(ct.detect(root=tempfile.mkdtemp(prefix="saint-topo-none-")))
        self.assertFalse(s["offered"])
        self.assertEqual(s["argv"], [])


if __name__ == "__main__":
    unittest.main()
