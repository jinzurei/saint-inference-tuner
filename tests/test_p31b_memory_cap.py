"""P31-2 tests: the RAM-scaled memory cap (memory_cap.py) and its use
in the Basalt launch plan. Every expected number is hand-computed from
the documented rule: the recommended cap is total RAM minus a desktop
reserve of max(1.5 GiB, 10 percent of total), rounded down to a whole
GiB, never below 4 GiB. P31-3 moved the override limit to the hard
ceiling (total minus 0.5 GiB, floored to 0.5 GiB steps: 14.0 on the
15078 MiB Laplace) and allows half-GiB overrides such as 13.5."""
import unittest

from saint_observer import memory_cap
from saint_observer.engines import basalt

MOUNTS_DISK = "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"
MEMINFO_15078 = "MemTotal:    15439872 kB\nMemFree:      8000000 kB\n"
# 15439872 kB = 15078 MiB exactly, the Laplace figure from the brief.


class TestDefaultCapHandComputed(unittest.TestCase):
    def test_laplace_15078_gives_13(self):
        # 14.72 GiB total; reserve max(1.5, 1.472) = 1.5 GiB;
        # floor(14.72 - 1.5) = floor(13.22) = 13.
        self.assertEqual(memory_cap.default_cap_gib(15078), 13)

    def test_8192_gives_6(self):
        # reserve max(1.5, 0.8) = 1.5 GiB; floor(8 - 1.5) = 6.
        self.assertEqual(memory_cap.default_cap_gib(8192), 6)

    def test_32768_gives_28(self):
        # reserve max(1.5, 3.2) = 3.2 GiB; floor(32 - 3.2) = 28.
        self.assertEqual(memory_cap.default_cap_gib(32768), 28)

    def test_4096_hits_the_4_gib_floor(self):
        # reserve max(1.5, 0.4) = 1.5 GiB; floor(4 - 1.5) = 2, then the
        # 4 GiB floor wins.
        self.assertEqual(memory_cap.default_cap_gib(4096), 4)

    def test_never_above_total_minus_1_gib(self):
        # A huge reserve share cannot push the cap past total - 1 GiB;
        # check the boundary directly on a machine where the rule binds.
        for total in (5120, 6144, 10240, 16384):
            cap = memory_cap.default_cap_gib(total)
            self.assertLessEqual(cap, total // 1024 - 1)
            self.assertGreaterEqual(cap, 4)


class TestOverrideOrder(unittest.TestCase):
    def test_cli_override_wins_over_env_and_default(self):
        cap, reason = memory_cap.memory_cap_gib(
            15078, override=12, environ={"SAINT_MEMORY_CAP_GIB": "9"})
        self.assertEqual(cap, 12)
        self.assertIn("--memory-cap-gib", reason)

    def test_env_wins_over_default(self):
        cap, reason = memory_cap.memory_cap_gib(
            15078, environ={"SAINT_MEMORY_CAP_GIB": "9"})
        self.assertEqual(cap, 9)
        self.assertIn("SAINT_MEMORY_CAP_GIB", reason)

    def test_default_reason_explains_the_scaling(self):
        cap, reason = memory_cap.memory_cap_gib(15078, environ={})
        self.assertEqual(cap, 13)
        self.assertIn("14.7 GiB", reason)
        self.assertIn("1.7 GiB kept free for the desktop", reason)
        self.assertIn("--memory-cap-gib", reason)

    def test_override_up_to_the_hard_ceiling_allowed(self):
        # 14.72 GiB total, so the hard ceiling is 14.0 (total minus
        # 0.5 GiB floored to 0.5); halves like 13.5 are allowed, 14.5
        # is refused.
        cap, _ = memory_cap.memory_cap_gib(15078, override=13)
        self.assertEqual(cap, 13)
        cap, _ = memory_cap.memory_cap_gib(15078, override=13.5)
        self.assertEqual(cap, 13.5)
        cap, _ = memory_cap.memory_cap_gib(15078, override=14)
        self.assertEqual(cap, 14.0)
        with self.assertRaises(ValueError):
            memory_cap.memory_cap_gib(15078, override=14.5)
        with self.assertRaises(ValueError):
            memory_cap.memory_cap_gib(15078,
                                      environ={"SAINT_MEMORY_CAP_GIB": "14.5"})

    def test_bad_override_values_refused(self):
        for bad in (0, -3, "abc", True):
            with self.assertRaises(ValueError):
                memory_cap.memory_cap_gib(15078, override=bad)
        with self.assertRaises(ValueError):
            memory_cap.memory_cap_gib(15078,
                                      environ={"SAINT_MEMORY_CAP_GIB": "x"})
        # an empty env value falls back to the scaled default
        cap, _ = memory_cap.memory_cap_gib(
            15078, environ={"SAINT_MEMORY_CAP_GIB": "  "})
        self.assertEqual(cap, 13)

    def test_bad_total_refused(self):
        for bad in (0, -1, "lots", None, True):
            with self.assertRaises(ValueError):
                memory_cap.memory_cap_gib(bad)


class TestMeminfoParsing(unittest.TestCase):
    def test_memtotal_kib_to_mib(self):
        self.assertEqual(
            memory_cap.total_ram_mib_from_meminfo(MEMINFO_15078), 15078.0)

    def test_missing_memtotal_refused(self):
        with self.assertRaises(ValueError):
            memory_cap.total_ram_mib_from_meminfo("MemFree: 1 kB\n")


class TestLaunchPlanUsesComputedCap(unittest.TestCase):
    def test_laplace_ram_gives_13g_scope(self):
        plan = basalt.launch_plan("/models/m.basalt", port=18283,
                                  log_dir="/var/log/saint-p31b",
                                  mounts_text=MOUNTS_DISK,
                                  total_ram_mib=15078)
        argv = plan["argv"]
        self.assertIn("MemoryMax=13G", argv)
        self.assertNotIn("MemoryMax=10G", argv)
        self.assertIn("ManagedOOMMemoryPressure=kill", argv)
        self.assertIn("ManagedOOMSwap=kill", argv)
        self.assertNotIn("MemoryHigh", " ".join(argv))
        self.assertEqual(plan["cap_gib"], 13)
        self.assertIn("14.7 GiB", plan["cap_reason"])
        self.assertIn("13 GiB", plan["cap"])
        self.assertIn("--memory-cap-gib", plan["cap"])

    def test_meminfo_text_is_accepted(self):
        plan = basalt.launch_plan("/models/m.basalt",
                                  log_dir="/var/log/saint-p31b",
                                  mounts_text=MOUNTS_DISK,
                                  meminfo_text=MEMINFO_15078)
        self.assertIn("MemoryMax=13G", plan["argv"])

    def test_cli_override_threads_through(self):
        plan = basalt.launch_plan("/models/m.basalt",
                                  log_dir="/var/log/saint-p31b",
                                  mounts_text=MOUNTS_DISK,
                                  total_ram_mib=15078, memory_cap_gib=11)
        self.assertIn("MemoryMax=11G", plan["argv"])
        self.assertEqual(plan["cap_gib"], 11)
        self.assertIn("--memory-cap-gib", plan["cap_reason"])

    def test_env_override_threads_through(self):
        plan = basalt.launch_plan("/models/m.basalt",
                                  log_dir="/var/log/saint-p31b",
                                  mounts_text=MOUNTS_DISK,
                                  total_ram_mib=15078,
                                  environ={"SAINT_MEMORY_CAP_GIB": "12"})
        self.assertIn("MemoryMax=12G", plan["argv"])
        self.assertEqual(plan["cap_gib"], 12)

    def test_too_large_override_refuses_the_plan(self):
        # 14 GiB is the hard ceiling on 15078 MiB and allowed; 14.5 is
        # above it and refused.
        with self.assertRaises(ValueError):
            basalt.launch_plan("/models/m.basalt",
                               log_dir="/var/log/saint-p31b",
                               mounts_text=MOUNTS_DISK,
                               total_ram_mib=15078, memory_cap_gib=14.5)


if __name__ == "__main__":
    unittest.main()
