"""Tests for saint_observer.cpu_topology against fake sysfs trees under
tempfile.mkdtemp. Trees are left in place for /tmp to reap; nothing is
deleted.
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

from saint_observer import cli, cpu_topology as ct


def temp_dir(prefix):
    root = tempfile.mkdtemp(prefix=prefix)
    print("PERSISTENT_CPU_TOPOLOGY_TEST_TEMP_PATH=%s" % root,
          file=sys.stderr, flush=True)
    return root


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
    root = temp_dir("saint-topo-285h-")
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
    root = temp_dir("saint-topo-plain8-")
    for i in range(8):
        add_cpu(root, i, siblings=str(i))
    add_node(root, 0, "0-7")
    return root


def make_two_node():
    root = temp_dir("saint-topo-2node-")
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
        root = temp_dir("saint-topo-cap-")
        for i in range(8):
            add_cpu(root, i, siblings=str(i),
                    capacity=1024 if i < 4 else 512)
        add_node(root, 0, "0-7")
        t = ct.detect(root=root)
        self.assertEqual(t["source"], "cpu_capacity")
        self.assertEqual((t["p_cores"], t["e_cores"]), (4, 4))
        self.assertEqual(t["p_cpus"], [0, 1, 2, 3])

    def test_missing_topology_counts_each_cpu_as_a_core(self):
        root = temp_dir("saint-topo-notopo-")
        for i in range(4):
            add_cpu(root, i)
        t = ct.detect(root=root)
        self.assertEqual(t["physical_cores"], 4)

    def test_empty_tree(self):
        t = ct.detect(root=temp_dir("saint-topo-empty-"))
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
        root = temp_dir("saint-topo-mask-")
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
        s = ct.suggest(ct.detect(root=temp_dir("saint-topo-none-")))
        self.assertFalse(s["offered"])
        self.assertEqual(s["argv"], [])


class OsGatedReport(unittest.TestCase):
    def test_linux_report_uses_sysfs_suggester_and_prio(self):
        report = ct.build_report(
            sensor={"os": "linux"},
            prio=2,
            root=make_285h(),
        )
        self.assertTrue(report["supported"])
        self.assertEqual(report["suggestion"]["argv"][-2:],
                         ["--prio", "2"])
        text = ct.render_text(report)
        self.assertIn("Linux: when support is confirmed, reads live CPU", text)
        self.assertIn("Windows:", text)
        self.assertIn("macOS:", text)
        self.assertIn("No speedup was measured or is claimed.", text)
        self.assertIn("stock weights only", text)

    def test_non_linux_and_unknown_os_never_inspect_or_recommend_sysfs(self):
        phrase = ct.UNKNOWN_PHRASE
        for os_name in ("windows", "macos", "unknown"):
            with self.subTest(os=os_name):
                report = ct.build_report(sensor={"os": os_name},
                                         root="/path/that/does/not/exist")
                self.assertFalse(report["supported"])
                self.assertIsNone(report["topology"])
                text = ct.render_text(report)
                self.assertEqual(text.count(phrase), 1)
                self.assertIn("Linux:", text)
                self.assertIn("Windows:", text)
                self.assertIn("macOS:", text)
                self.assertIn("No placement is recommended.", text)

    def test_linux_without_readable_topology_declines(self):
        report = ct.build_report(sensor={"os": "linux"},
                                 root=temp_dir("saint-topo-report-empty-"))
        self.assertFalse(report["supported"])
        self.assertIn(ct.UNKNOWN_PHRASE, ct.render_text(report))

    def test_linux_report_rejects_invalid_priority(self):
        with self.assertRaises(ValueError):
            ct.build_report(sensor={"os": "linux"},
                            prio=4,
                            root=make_plain8())

    def test_usage_error_marks_linux_support_unknown_without_sysfs_topology(self):
        with mock.patch.object(ct, "detect", return_value={"physical_cores": 0}):
            notes = ct.usage_error_os_explanation({"os": "linux"})
        self.assertEqual(notes.count(ct.UNKNOWN_PHRASE), 1)
        self.assertIn("Linux:", notes)
        self.assertIn("Windows:", notes)
        self.assertIn("macOS:", notes)

    def test_cli_topology_error_prints_os_explanation_and_exits_two(self):
        err = io.StringIO()
        with mock.patch.object(ct, "detect",
                               side_effect=OSError("sysfs read failed")):
            with contextlib.redirect_stderr(err):
                result = cli.main(["cpu-topology"])
        self.assertEqual(result, 2)
        text = err.getvalue()
        self.assertIn("sysfs read failed", text)
        self.assertEqual(text.count(ct.UNKNOWN_PHRASE), 1)
        for system in ("Linux:", "Windows:", "macOS:"):
            self.assertIn(system, text)


if __name__ == "__main__":
    unittest.main()
