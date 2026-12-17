"""P31-3 tests: the memory size setting (memory_cap.py model, the
saint-tuner memory command, the web UI slider endpoints) and the Basalt
mapping of the chosen size. Every expected number is hand-computed from
the documented rules: recommended = total minus max(1.5 GiB, 10 percent)
rounded down to a whole GiB (never below 4); safe max = total minus the
reserve floored to 0.5 GiB; hard ceiling = total minus 0.5 GiB floored
to 0.5 GiB. Bar characters come from cumulative rounding of each
segment's share of the 50-character bar."""
import io
import json
import os
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request

from saint_observer import hints, memory_cap, web_ui
from saint_observer.engines import basalt

MOUNTS_DISK = "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"

SWAPS_ZRAM = ("Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
              "/dev/zram0                              partition\t8388608\t0\t-2\n")
SWAPS_DISK = ("Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
              "/dev/nvme0n1p3                          partition\t8388608\t0\t-2\n")


def meminfo(total_mib, avail_mib, shmem_mib=100, swap_total_mib=8192,
            swap_free_mib=8192):
    return ("MemTotal:       %d kB\n"
            "MemAvailable:   %d kB\n"
            "Shmem:          %d kB\n"
            "SwapTotal:      %d kB\n"
            "SwapFree:       %d kB\n"
            % (total_mib * 1024, avail_mib * 1024, shmem_mib * 1024,
               swap_total_mib * 1024, swap_free_mib * 1024))


# Laplace: 15078 MiB total, 11238 MiB available -> system and apps
# exactly 3840 MiB = 3.75 GiB when tmpfs holds nothing.
MEMINFO_LAPLACE = meminfo(15078, 11238)
# An 8 GiB machine: 2560 MiB = 2.5 GiB for system and apps.
MEMINFO_8G = meminfo(8192, 5632)
# A 32 GiB machine: 4096 MiB = 4.0 GiB for system and apps.
MEMINFO_32G = meminfo(32768, 28672)

GIB = float(1 << 30)


def snap(meminfo_text, tmpfs_bytes=0, swaps_text=SWAPS_ZRAM):
    return memory_cap.machine_memory(
        meminfo_text=meminfo_text, tmpfs_used_bytes=tmpfs_bytes,
        swaps_text=swaps_text, sys_block_names=["zram0"],
        vram_total_mib=16311, vram_used_mib=2000)


class TestCapsHandComputed(unittest.TestCase):
    def test_laplace_15078(self):
        # 14.7246 GiB total; reserve max(1.5, 1.472) = 1.5;
        # recommended floor(13.22) = 13; safe max floor_half(13.22) =
        # 13.0; hard ceiling floor_half(14.22) = 14.0.
        self.assertEqual(memory_cap.default_cap_gib(15078), 13)
        self.assertEqual(memory_cap.safe_max_gib(15078), 13.0)
        self.assertEqual(memory_cap.hard_ceiling_gib(15078), 14.0)

    def test_8gib_machine(self):
        # reserve max(1.5, 0.8) = 1.5; recommended floor(6.5) = 6;
        # safe max floor_half(6.5) = 6.5; ceiling floor_half(7.5) = 7.5.
        self.assertEqual(memory_cap.default_cap_gib(8192), 6)
        self.assertEqual(memory_cap.safe_max_gib(8192), 6.5)
        self.assertEqual(memory_cap.hard_ceiling_gib(8192), 7.5)

    def test_32gib_machine(self):
        # reserve max(1.5, 3.2) = 3.2; recommended floor(28.8) = 28;
        # safe max floor_half(28.8) = 28.5; ceiling floor_half(31.5) =
        # 31.5.
        self.assertEqual(memory_cap.default_cap_gib(32768), 28)
        self.assertEqual(memory_cap.safe_max_gib(32768), 28.5)
        self.assertEqual(memory_cap.hard_ceiling_gib(32768), 31.5)


class TestBarHandComputed(unittest.TestCase):
    def chars(self, segments):
        return [(s["label"], s["chars"]) for s in segments]

    def test_laplace_bar(self):
        # total 14.724609375 GiB; system 3.75; Saint min(13, 10.9746)
        # = 10.9746; kept 0. Boundary after system: round(3.75 /
        # 14.724609375 * 50) = round(12.7335) = 13; Saint runs to 50.
        s = snap(MEMINFO_LAPLACE)
        segs = memory_cap.bar_segments(s["total_gib"],
                                       s["system_and_apps_gib"],
                                       s["tmpfs_held_gib"], 13.0)
        self.assertEqual(self.chars(segs),
                         [("system and apps", 13), ("Saint can use", 37),
                          ("kept free for your desktop", 0)])
        self.assertAlmostEqual(segs[0]["gib"], 3.75)
        self.assertAlmostEqual(segs[1]["gib"], 10.974609375)

    def test_8gib_bar(self):
        # system 2.5 -> round(2.5/8*50) = round(15.625) = 16; Saint
        # min(6, 5.5) = 5.5 -> to 50, 34 chars; kept 0.
        s = snap(MEMINFO_8G)
        segs = memory_cap.bar_segments(s["total_gib"],
                                       s["system_and_apps_gib"],
                                       s["tmpfs_held_gib"], 6.0)
        self.assertEqual(self.chars(segs),
                         [("system and apps", 16), ("Saint can use", 34),
                          ("kept free for your desktop", 0)])

    def test_32gib_bar(self):
        # system 4.0 -> round(4/32*50) = round(6.25) = 6; Saint
        # min(28, 28) = 28 -> 44 chars; kept 0.
        s = snap(MEMINFO_32G)
        segs = memory_cap.bar_segments(s["total_gib"],
                                       s["system_and_apps_gib"],
                                       s["tmpfs_held_gib"], 28.0)
        self.assertEqual(self.chars(segs),
                         [("system and apps", 6), ("Saint can use", 44),
                          ("kept free for your desktop", 0)])

    def test_tmpfs_segment_only_above_a_tenth_of_a_gib(self):
        # 2 GiB held in /tmp: system 3.75 - 2 = 1.75; boundaries
        # round(1.75/14.7246*50) = 6, round(3.75/14.7246*50) = 13,
        # then Saint to 50.
        s = snap(MEMINFO_LAPLACE, tmpfs_bytes=int(2 * GIB))
        self.assertAlmostEqual(s["system_and_apps_gib"], 1.75)
        segs = memory_cap.bar_segments(s["total_gib"],
                                       s["system_and_apps_gib"],
                                       s["tmpfs_held_gib"], 13.0)
        self.assertEqual(self.chars(segs),
                         [("system and apps", 6), ("/tmp", 7),
                          ("Saint can use", 37),
                          ("kept free for your desktop", 0)])
        # 0.05 GiB folds into the system segment instead
        s2 = snap(MEMINFO_LAPLACE, tmpfs_bytes=int(0.05 * GIB))
        segs2 = memory_cap.bar_segments(s2["total_gib"],
                                        s2["system_and_apps_gib"],
                                        s2["tmpfs_held_gib"], 13.0)
        self.assertNotIn("/tmp", [x["label"] for x in segs2])

    def test_bar_line_is_50_chars_with_a_legend(self):
        s = snap(MEMINFO_LAPLACE)
        lines = memory_cap.render_bar(memory_cap.bar_segments(
            s["total_gib"], s["system_and_apps_gib"],
            s["tmpfs_held_gib"], 13.0))
        self.assertEqual(len(lines[0]), 50)
        joined = "\n".join(lines)
        for label in ("system and apps", "Saint can use",
                      "kept free for your desktop"):
            self.assertIn(label, joined)
        self.assertIn("3.75 GiB", joined)


class TestMachineMemory(unittest.TestCase):
    def test_system_and_apps_never_below_zero(self):
        s = snap(meminfo(8192, 8192))      # available == total
        self.assertEqual(s["system_and_apps_gib"], 0.0)

    def test_zram_detection(self):
        self.assertTrue(snap(MEMINFO_LAPLACE,
                             swaps_text=SWAPS_ZRAM)["swap_is_zram"])
        self.assertFalse(snap(MEMINFO_LAPLACE,
                              swaps_text=SWAPS_DISK,
                              )["swap_is_zram"])
        # a named non-zram device wins over a stray zram block device
        self.assertFalse(memory_cap.swaps_have_zram(
            SWAPS_DISK, ["zram0", "nvme0n1"], swap_total_mib=8192))
        # the /sys/block listing is the fallback when /proc/swaps is
        # empty or unreadable but meminfo says swap exists
        self.assertTrue(memory_cap.swaps_have_zram(
            None, ["zram0"], swap_total_mib=8192))
        self.assertFalse(memory_cap.swaps_have_zram(
            None, ["nvme0n1"], swap_total_mib=8192))

    def test_fields(self):
        s = snap(MEMINFO_LAPLACE)
        self.assertAlmostEqual(s["total_gib"], 14.724609375)
        self.assertAlmostEqual(s["available_gib"], 10.974609375)
        self.assertAlmostEqual(s["shmem_gib"], 100 / 1024.0)
        self.assertEqual(s["swap_total_gib"], 8.0)
        self.assertEqual(s["vram_total_gib"], 16311 / 1024.0)


class TestOverridesAndWarning(unittest.TestCase):
    def test_half_steps_allowed_up_to_the_hard_ceiling(self):
        for ok in (4, 13, 13.5, 14):
            cap, _ = memory_cap.memory_cap_gib(15078, override=ok)
            self.assertEqual(cap, float(ok))
        cap, _ = memory_cap.memory_cap_gib(
            15078, environ={"SAINT_MEMORY_CAP_GIB": "13.5"})
        self.assertEqual(cap, 13.5)

    def test_above_hard_ceiling_refused(self):
        for bad in (14.5, 15, 20):
            with self.assertRaises(ValueError):
                memory_cap.memory_cap_gib(15078, override=bad)
        with self.assertRaises(ValueError):
            memory_cap.memory_cap_gib(15078,
                                      environ={"SAINT_MEMORY_CAP_GIB":
                                               "14.5"})

    def test_off_step_and_too_small_refused(self):
        for bad in (13.3, 3.5, 0, -1, "abc", True):
            with self.assertRaises(ValueError):
                memory_cap.memory_cap_gib(15078, override=bad)

    def test_warning_between_safe_max_and_ceiling(self):
        self.assertIsNone(memory_cap.cap_warning(13.0, 15078))
        for cap in (13.5, 14.0):
            self.assertEqual(memory_cap.cap_warning(cap, 15078),
                             memory_cap.ABOVE_SAFE_MAX_WARNING)
        a = memory_cap.assess(15078, override=13.5)
        self.assertEqual(a["warning"], memory_cap.ABOVE_SAFE_MAX_WARNING)
        a = memory_cap.assess(15078)
        self.assertIsNone(a["warning"])
        self.assertEqual(a["recommended_gib"], 13.0)
        self.assertEqual(a["safe_max_gib"], 13.0)
        self.assertEqual(a["hard_ceiling_gib"], 14.0)

    def test_precedence_flag_env_saved_default(self):
        cap, reason = memory_cap.memory_cap_gib(
            15078, override=12, environ={"SAINT_MEMORY_CAP_GIB": "11"},
            saved=10)
        self.assertEqual(cap, 12)
        self.assertIn("--memory-cap-gib", reason)
        cap, reason = memory_cap.memory_cap_gib(
            15078, environ={"SAINT_MEMORY_CAP_GIB": "11"}, saved=10)
        self.assertEqual(cap, 11)
        cap, reason = memory_cap.memory_cap_gib(15078, environ={},
                                                saved=13.5)
        self.assertEqual(cap, 13.5)
        self.assertIn("saved setting", reason)
        cap, reason = memory_cap.memory_cap_gib(15078, environ={})
        self.assertEqual(cap, 13)
        self.assertIn("recommended", reason)


class TestSettingStore(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="p31c-state-")

    def test_nothing_saved_means_none(self):
        self.assertIsNone(memory_cap.saved_setting_gib(self.dir))

    def test_save_appends_and_logs_old_and_new(self):
        rec1 = memory_cap.save_setting_gib(13.5, None, state_dir=self.dir,
                                           iso="2026-12-14T03:00:00Z")
        self.assertEqual(rec1["new_cap_gib"], 13.5)
        self.assertIsNone(rec1["old_cap_gib"])
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 13.5)
        rec2 = memory_cap.save_setting_gib(14.0, 13.5, state_dir=self.dir,
                                           iso="2026-12-14T03:01:00Z")
        self.assertEqual(rec2["old_cap_gib"], 13.5)
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 14.0)
        with open(rec1["setting_path"], encoding="utf-8") as f:
            lines = [json.loads(x) for x in f if x.strip()]
        self.assertEqual(len(lines), 2)          # append-only
        self.assertEqual(lines[0]["kind"], "saint-memory-setting")
        with open(rec1["log_path"], encoding="utf-8") as f:
            log = [json.loads(x) for x in f if x.strip()]
        self.assertEqual([e["event"] for e in log],
                         ["memory-cap-set", "memory-cap-set"])
        self.assertEqual(log[1]["old_cap_gib"], 13.5)
        self.assertEqual(log[1]["new_cap_gib"], 14.0)


class TestCmdMemory(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="p31c-cmd-")
        self.snapshot = snap(MEMINFO_LAPLACE)

    def io(self, answers=()):
        it = iter(answers)
        return memory_cap.MemoryIo(
            snapshot=self.snapshot, state_dir=self.dir,
            has_tty=lambda: True, ask=lambda prompt: next(it, None),
            environ={})

    def args(self, **kw):
        base = dict(set_gib=None, reset=False, model=None, json=False)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_view_is_advice_only(self):
        out, err = io.StringIO(), io.StringIO()
        rc = memory_cap.cmd_memory(self.args(), out=out, err=err,
                                   io=self.io())
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("Memory for Saint", text)
        self.assertIn("recommended: 13 GiB", text)
        self.assertIn("safe max: 13.0 GiB", text)
        self.assertIn("hard ceiling: 14.0 GiB", text)
        self.assertIn("current saved setting: none", text)
        self.assertIn(memory_cap.GOING_HIGHER_LINE, text)
        for field in ("what:", "pros:", "cons:", "who:"):
            self.assertIn(field, text)
        self.assertNotIn("\u2013", text)
        self.assertNotIn("\u2014", text)
        self.assertFalse(os.path.exists(
            memory_cap.setting_path(self.dir)))

    def test_set_declined_writes_nothing(self):
        out, err = io.StringIO(), io.StringIO()
        rc = memory_cap.cmd_memory(self.args(set_gib=13.5), out=out,
                                   err=err, io=self.io(answers=["n\n"]))
        self.assertEqual(rc, 2)
        self.assertIn("Not applied", out.getvalue())
        self.assertFalse(os.path.exists(
            memory_cap.setting_path(self.dir)))
        self.assertIsNone(memory_cap.saved_setting_gib(self.dir))

    def test_set_accepted_writes_profile_and_log(self):
        out, err = io.StringIO(), io.StringIO()
        rc = memory_cap.cmd_memory(self.args(set_gib=13.5), out=out,
                                   err=err, io=self.io(answers=["y\n"]))
        self.assertEqual(rc, 0)
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 13.5)
        with open(memory_cap.setting_log_path(self.dir),
                  encoding="utf-8") as f:
            log = [json.loads(x) for x in f if x.strip()]
        self.assertEqual(log[-1]["event"], "memory-cap-set")
        self.assertIsNone(log[-1]["old_cap_gib"])
        self.assertEqual(log[-1]["new_cap_gib"], 13.5)
        self.assertIn("13.5 GiB", out.getvalue())

    def test_set_above_ceiling_refused_before_any_prompt(self):
        asked = []
        io_ = memory_cap.MemoryIo(
            snapshot=self.snapshot, state_dir=self.dir,
            has_tty=lambda: True,
            ask=lambda prompt: asked.append(prompt) or "y\n",
            environ={})
        rc = memory_cap.cmd_memory(self.args(set_gib=14.5),
                                   out=io.StringIO(),
                                   err=io.StringIO(), io=io_)
        self.assertEqual(rc, 2)
        self.assertEqual(asked, [])
        self.assertIsNone(memory_cap.saved_setting_gib(self.dir))

    def test_no_terminal_refuses(self):
        io_ = memory_cap.MemoryIo(snapshot=self.snapshot,
                                  state_dir=self.dir,
                                  has_tty=lambda: False, environ={})
        out, err = io.StringIO(), io.StringIO()
        rc = memory_cap.cmd_memory(self.args(set_gib=13.5), out=out,
                                   err=err, io=io_)
        self.assertEqual(rc, 2)
        self.assertIn("interactive terminal", err.getvalue())
        self.assertIsNone(memory_cap.saved_setting_gib(self.dir))

    def test_reset_goes_back_to_recommended(self):
        memory_cap.save_setting_gib(13.5, None, state_dir=self.dir)
        out, err = io.StringIO(), io.StringIO()
        rc = memory_cap.cmd_memory(self.args(reset=True), out=out,
                                   err=err, io=self.io(answers=["y\n"]))
        self.assertEqual(rc, 0)
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 13.0)
        with open(memory_cap.setting_log_path(self.dir),
                  encoding="utf-8") as f:
            log = [json.loads(x) for x in f if x.strip()]
        self.assertEqual(log[-1]["event"], "memory-cap-reset")
        self.assertEqual(log[-1]["old_cap_gib"], 13.5)
        self.assertEqual(log[-1]["new_cap_gib"], 13.0)

    def test_view_with_model_shows_what_fits(self):
        out = io.StringIO()
        rc = memory_cap.cmd_memory(
            self.args(model="/models/Qwen4-35B-A3B-NVFP4.basalt"),
            out=out, err=io.StringIO(), io=self.io())
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("what fits", text)
        self.assertIn("verified (p31b-cap13g-20261214-025106", text)


class TestWhatFits(unittest.TestCase):
    NVFP4 = "/models/Qwen4-35B-A3B-NVFP4.basalt"

    def test_anchor_caps_are_verified(self):
        for cap, tps in ((10.0, 211.25), (13.0, 276.05), (13.5, 240.4),
                         (14.0, 281.95)):
            fit = memory_cap.what_fits(cap, model_path=self.NVFP4)
            self.assertEqual(fit["speed_tps"], tps)
            self.assertIn("verified", fit["speed_basis"])
            self.assertIn("p3", fit["speed_basis"])
        fit = memory_cap.what_fits(13.0, model_path=self.NVFP4)
        self.assertEqual(fit["experts_ram_gib"], 5.7)
        self.assertEqual(fit["experts_disk_gib"], 0.1)
        self.assertEqual(fit["label"], "changes output")

    def test_interpolation_is_labeled_estimated(self):
        # halfway between the 10 and 13 GiB anchors:
        # (211.25 + 276.05) / 2 = 243.65, RAM (2.9 + 5.7) / 2 = 4.3,
        # SSD (2.7 + 0.1) / 2 = 1.4
        fit = memory_cap.what_fits(11.5, model_path=self.NVFP4)
        self.assertAlmostEqual(fit["speed_tps"], 243.65)
        self.assertEqual(fit["speed_basis"], "estimated, from Laplace runs")
        self.assertAlmostEqual(fit["experts_ram_gib"], 4.3)
        self.assertAlmostEqual(fit["experts_disk_gib"], 1.4)

    def test_outside_the_measured_range_clamps_and_says_so(self):
        fit = memory_cap.what_fits(15.0, model_path=self.NVFP4)
        self.assertEqual(fit["speed_tps"], 281.95)
        self.assertEqual(fit["speed_basis"], "estimated, from Laplace runs")
        self.assertTrue(any("outside the measured range" in n
                            for n in fit["notes"]))
        # 6.0 is inside the measured range: interpolation between the
        # 5.2 and 10 GiB anchors, 140.2 + (0.8/4.8) * 71.05 = 152.04
        fit = memory_cap.what_fits(6.0, model_path=self.NVFP4)
        self.assertAlmostEqual(fit["speed_tps"], 152.04, places=2)
        self.assertEqual(fit["speed_basis"], "estimated, from Laplace runs")
        # below every anchor the lowest one is shown
        fit = memory_cap.what_fits(4.0, model_path=self.NVFP4)
        self.assertEqual(fit["speed_tps"], 140.2)
        self.assertEqual(fit["speed_basis"], "estimated, from Laplace runs")

    def test_stq_pack_cap_barely_matters(self):
        fit = memory_cap.what_fits(
            13.0, model_path="/models/Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt")
        self.assertEqual(fit["speed_tps"], 325.7)
        self.assertIn("verified", fit["speed_basis"])
        self.assertEqual(fit["experts_ram_gib"], 0.5)
        self.assertTrue(any("barely matters" in n for n in fit["notes"]))
        self.assertEqual(fit["label"], "changes output")

    def test_gguf_split_and_unknown_speed(self):
        fit = memory_cap.what_fits(13.0, model_path="/models/big.gguf",
                                   size_bytes=int(30 * GIB),
                                   vram_free_gib=15.0)
        self.assertEqual(fit["experts_vram_gib"], 15.0)
        self.assertEqual(fit["experts_ram_gib"], 13.0)
        self.assertEqual(fit["experts_disk_gib"], 2.0)
        self.assertIsNone(fit["speed_tps"])
        self.assertTrue(any("unknown until measured" in n
                            for n in fit["notes"]))

    def test_gguf_without_vram_probe(self):
        fit = memory_cap.what_fits(13.0, model_path="/models/m.gguf",
                                   size_bytes=int(20 * GIB),
                                   vram_free_gib=None)
        self.assertIsNone(fit["experts_vram_gib"])
        self.assertEqual(fit["experts_ram_gib"], 13.0)
        self.assertEqual(fit["experts_disk_gib"], 7.0)
        self.assertTrue(any("free VRAM is unknown" in n
                            for n in fit["notes"]))


class TestBasaltMapping(unittest.TestCase):
    def test_whole_and_half_gib_scope_sizes(self):
        self.assertEqual(basalt.memory_max_arg(13), "MemoryMax=13G")
        self.assertEqual(basalt.memory_max_arg(13.5), "MemoryMax=13824M")
        self.assertEqual(basalt.memory_max_arg(14.0), "MemoryMax=14G")

    def test_reserve_rule(self):
        self.assertEqual(basalt.ram_reserve_for_cap(13, 13), 512)
        self.assertEqual(basalt.ram_reserve_for_cap(14, 13), 512)
        self.assertEqual(basalt.ram_reserve_for_cap(12, 13), 1024)

    def test_launch_plan_uses_512_at_or_above_recommended(self):
        plan = basalt.launch_plan("/models/m.basalt",
                                  log_dir="/var/log/saint-p31c",
                                  mounts_text=MOUNTS_DISK,
                                  total_ram_mib=15078)
        argv = plan["serve_argv"]
        self.assertEqual(argv[argv.index("--ram-reserve-mib") + 1], "512")
        self.assertEqual(plan["ram_reserve_mib"], 512)
        self.assertIsNone(plan["cap_warning"])

    def test_launch_plan_keeps_1024_below_recommended(self):
        plan = basalt.launch_plan("/models/m.basalt",
                                  log_dir="/var/log/saint-p31c",
                                  mounts_text=MOUNTS_DISK,
                                  total_ram_mib=15078, memory_cap_gib=10)
        argv = plan["serve_argv"]
        self.assertEqual(argv[argv.index("--ram-reserve-mib") + 1],
                         "1024")

    def test_launch_plan_half_gib_and_warning(self):
        plan = basalt.launch_plan("/models/m.basalt",
                                  log_dir="/var/log/saint-p31c",
                                  mounts_text=MOUNTS_DISK,
                                  total_ram_mib=15078, memory_cap_gib=13.5)
        self.assertIn("MemoryMax=13824M", plan["argv"])
        self.assertEqual(plan["cap_gib"], 13.5)
        self.assertEqual(plan["cap_warning"],
                         memory_cap.ABOVE_SAFE_MAX_WARNING)

    def test_launch_plan_uses_the_saved_setting(self):
        plan = basalt.launch_plan("/models/m.basalt",
                                  log_dir="/var/log/saint-p31c",
                                  mounts_text=MOUNTS_DISK,
                                  total_ram_mib=15078, saved_cap_gib=14.0)
        self.assertIn("MemoryMax=14G", plan["argv"])
        self.assertEqual(plan["cap_gib"], 14.0)
        self.assertIn("saved setting", plan["cap_reason"])
        # the explicit flag and the env var still win over it
        plan = basalt.launch_plan("/models/m.basalt",
                                  log_dir="/var/log/saint-p31c",
                                  mounts_text=MOUNTS_DISK,
                                  total_ram_mib=15078, memory_cap_gib=11,
                                  saved_cap_gib=14.0)
        self.assertIn("MemoryMax=11G", plan["argv"])
        plan = basalt.launch_plan("/models/m.basalt",
                                  log_dir="/var/log/saint-p31c",
                                  mounts_text=MOUNTS_DISK,
                                  total_ram_mib=15078,
                                  environ={"SAINT_MEMORY_CAP_GIB": "12"},
                                  saved_cap_gib=14.0)
        self.assertIn("MemoryMax=12G", plan["argv"])

    def test_stq_275_gets_spec_12_nvfp4_stays_plain(self):
        plan = basalt.launch_plan(
            "/models/Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt",
            log_dir="/var/log/saint-p31c", mounts_text=MOUNTS_DISK,
            total_ram_mib=15078)
        serve = plan["serve_argv"]
        self.assertEqual(serve[serve.index("--spec") + 1], "12")
        plan = basalt.launch_plan(
            "/models/Qwen4-35B-A3B-NVFP4.basalt",
            log_dir="/var/log/saint-p31c", mounts_text=MOUNTS_DISK,
            total_ram_mib=15078)
        self.assertNotIn("--spec", plan["serve_argv"])
        self.assertEqual(
            plan["serve_argv"][plan["serve_argv"].index("--kv") + 1],
            "int8")


class TestWebUiMemory(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="p31c-web-")
        self.snapshot = snap(MEMINFO_LAPLACE)

        def memory_json():
            view = memory_cap.memory_view(memory_cap.MemoryIo(
                snapshot=self.snapshot, state_dir=self.dir, environ={}))
            view["models_what_fits"] = []
            view["lay"] = hints.lay("control:memory")
            return view

        def memory_save(cap):
            new = memory_cap.parse_cap_value(cap, "the web UI save",
                                             self.snapshot["total_mib"])
            old = memory_cap.saved_setting_gib(self.dir)
            return memory_cap.save_setting_gib(new, old,
                                               state_dir=self.dir)

        deps = {
            "find_models": lambda: {"hardware": {}, "models": []},
            "plan": lambda: {"actions": []},
            "gpu_unlock": lambda: {"ok": True},
            "export": lambda m: {},
            "memory": memory_json,
            "memory_save": memory_save,
        }
        self.server = web_ui.make_server("127.0.0.1", 0, deps=deps)
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path,
                                        timeout=10) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")

    def post(self, path, body):
        req = urllib.request.Request(self.base + path,
                                     data=json.dumps(body).encode(),
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")

    def test_get_memory_numbers(self):
        code, body = self.get("/api/memory")
        d = json.loads(body)
        self.assertEqual(code, 200)
        self.assertTrue(d["ok"])
        self.assertEqual(d["recommended_gib"], 13.0)
        self.assertEqual(d["safe_max_gib"], 13.0)
        self.assertEqual(d["hard_ceiling_gib"], 14.0)
        self.assertEqual(d["slider"], {"min_gib": 4.0, "max_gib": 14.0,
                                       "step_gib": 0.5})
        self.assertIsNone(d["saved_gib"])
        labels = [s["label"] for s in d["segments"]]
        self.assertEqual(labels, ["system and apps", "Saint can use",
                                  "kept free for your desktop"])
        self.assertIn("warning_text", d)
        self.assertEqual(set(d["lay"]), {
            "what", "why", "technical", "pros", "cons", "who"})

    def test_post_without_confirm_refused(self):
        code, body = self.post("/api/memory", {"cap_gib": 13.5})
        d = json.loads(body)
        self.assertEqual(code, 400)
        self.assertFalse(d["ok"])
        self.assertIn("confirm", d["error"])
        self.assertIsNone(memory_cap.saved_setting_gib(self.dir))
        code, body = self.post("/api/memory",
                               {"cap_gib": 13.5, "confirm": False})
        self.assertEqual(code, 400)
        self.assertIsNone(memory_cap.saved_setting_gib(self.dir))

    def test_post_with_confirm_saves_and_logs(self):
        code, body = self.post("/api/memory",
                               {"cap_gib": 13.5, "confirm": True})
        d = json.loads(body)
        self.assertEqual(code, 200)
        self.assertTrue(d["ok"])
        self.assertEqual(d["change"]["new_cap_gib"], 13.5)
        self.assertIsNone(d["change"]["old_cap_gib"])
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 13.5)
        with open(memory_cap.setting_log_path(self.dir),
                  encoding="utf-8") as f:
            log = [json.loads(x) for x in f if x.strip()]
        self.assertEqual(log[-1]["event"], "memory-cap-set")
        self.assertEqual(log[-1]["new_cap_gib"], 13.5)

    def test_post_above_ceiling_refused(self):
        code, body = self.post("/api/memory",
                               {"cap_gib": 14.5, "confirm": True})
        self.assertEqual(code, 400)
        self.assertIn("refused", json.loads(body)["error"])
        self.assertIsNone(memory_cap.saved_setting_gib(self.dir))

    def test_post_to_readonly_routes_still_405(self):
        code, _ = self.post("/api/plan", {})
        self.assertEqual(code, 405)

    def test_page_has_the_memory_panel(self):
        code, body = self.get("/")
        self.assertEqual(code, 200)
        for needle in ("Memory for Saint", "mem-slider", "membar",
                       "mem-warning", "/api/memory", "confirm("):
            self.assertIn(needle, body)
        self.assertNotIn("\u2013", body)
        self.assertNotIn("\u2014", body)


class TestLayTermsAndText(unittest.TestCase):
    def test_new_lay_entries_complete(self):
        for key in ("control:memory", "hint:memory_ceiling"):
            lay = hints.lay(key)
            self.assertIsNotNone(lay, key)
            for field in ("what", "pros", "cons", "who"):
                self.assertGreater(len(lay[field]), 24,
                                   "%s.%s" % (key, field))
                self.assertNotIn("\u2014", lay[field])
                self.assertNotIn("\u2013", lay[field])
        self.assertEqual(hints.lay_problems(), [])

    def test_what_fits_render_has_no_dashes_and_plain_labels(self):
        fit = memory_cap.what_fits(
            13.0, model_path="/models/Qwen4-35B-A3B-NVFP4.basalt")
        text = "\n".join(memory_cap.render_what_fits(fit))
        self.assertIn("verified", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)


class TestCurrentCapWithoutModel(unittest.TestCase):
    """The saved setting shows up in saint-tuner memory even when no
    model is downloaded, and start --help describes the current rule."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="p31c-nomodel-")
        self.snapshot = snap(MEMINFO_LAPLACE)

    def io(self, answers=()):
        it = iter(answers)
        return memory_cap.MemoryIo(
            snapshot=self.snapshot, state_dir=self.dir,
            has_tty=lambda: True, ask=lambda prompt: next(it, None),
            environ={})

    def args(self, **kw):
        base = dict(set_gib=None, reset=False, model=None, json=False)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_saved_cap_shows_without_any_model(self):
        memory_cap.save_setting_gib(12.5, None, state_dir=self.dir)
        out, err = io.StringIO(), io.StringIO()
        rc = memory_cap.cmd_memory(self.args(), out=out, err=err,
                                   io=self.io())
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("current saved setting: 12.5 GiB", text)
        self.assertIn("size Saint would use now: 12.5 GiB", text)
        self.assertIn("saved setting", text)
        # no model was passed and none was scanned for
        self.assertNotIn("what fits:", text)

    def test_start_help_matches_the_current_rule(self):
        from saint_observer import cli
        ap = cli.build_parser(prog="saint-tuner")
        sub = None
        for action in ap._actions:
            choices = getattr(action, "choices", None)
            if choices and "start" in choices:
                sub = choices["start"]
        self.assertIsNotNone(sub)
        out = io.StringIO()
        sub.print_help(file=out)
        text = out.getvalue()
        self.assertIn("hard ceiling", text)
        self.assertIn("minus 0.5 GiB", text)
        self.assertNotIn("minus 1 GiB", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)


if __name__ == "__main__":
    unittest.main()
