"""P31-5 tests: the opt-in Swift Basalt pack (a fine-tune of the stock
Qwen4-35B-A3B attention weights, labeled "different model, changes
output"). Allow-list (ukisai org only), block-list (abliterated,
heretic, uncensored), opt-in-only behavior and labels. The measured
numbers come from the verified window report swift-test-20261214-034029.
"""
import unittest

from saint_observer import engine_recommender as er
from saint_observer import guided_start, hints, update2_findings as uf
from saint_observer.engines import basalt

LAPLACE = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_mb": 16311,
           "ram_mb": 15078, "compute_cap": "12.0", "gpu_arch": "Blackwell",
           "pcie_gen": 4, "pcie_width": 8, "platform": "linux"}

MOUNTS_DISK = "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"
SWIFT_FILE = basalt.SWIFT_PACK["file"]


class TestAllowAndBlockLists(unittest.TestCase):
    def test_ukisai_swift_pack_is_known(self):
        pack = basalt.swift_pack_for("ukisai/Swift-Qwen4-35B-A3B-Basalt",
                                     SWIFT_FILE)
        self.assertEqual(pack["id"], "swift-qwen4-35b-a3b-nvfp4")
        self.assertEqual(pack["sha256"],
                         "e8b3afdd3494e4b6230fe15e627bda6fdac972787de71107"
                         "01f55f3fce307052")
        self.assertEqual(pack["size_bytes"], 34384266875)
        self.assertEqual(pack["min_basalt"], "0.7.0")
        self.assertEqual(pack["label"], "different model, changes output")
        self.assertTrue(pack["opt_in"])

    def test_other_orgs_refused_for_swift(self):
        for repo in ("someone/Swift-Qwen4-35B-A3B-Basalt",
                     "UKISAI2/Swift-Qwen4-35B-A3B-Basalt",
                     "jesdga/Swift-Qwen4-35B-A3B-Basalt"):
            with self.assertRaises(ValueError) as ctx:
                basalt.swift_pack_for(repo, SWIFT_FILE)
            self.assertIn("ukisai", str(ctx.exception))

    def test_non_swift_repo_is_not_the_swift_pack(self):
        self.assertIsNone(
            basalt.swift_pack_for("jesdga/Qwen4-35B-A3B-Basalt",
                                  "Qwen4-35B-A3B-NVFP4.basalt"))

    def test_wrong_swift_file_refused(self):
        with self.assertRaises(ValueError):
            basalt.swift_pack_for("ukisai/Swift-Qwen4-35B-A3B-Basalt",
                                  "Swift-Qwen4-35B-A3B-MXFP8.basalt")

    def test_blocked_names_refused_case_insensitive(self):
        for bad in ("abliterated", "Abliterated", "HERETIC", "uncensored"):
            with self.assertRaises(ValueError) as ctx:
                basalt.check_pack_name("Qwen4-35B-%s-Pack" % bad)
            self.assertIn("refused", str(ctx.exception))
        # and through the launch plan too
        with self.assertRaises(ValueError):
            basalt.launch_plan("/models/Qwen4-abliterated.basalt",
                               log_dir="/var/log/saint-p31e",
                               mounts_text=MOUNTS_DISK,
                               total_ram_mib=15078)


class TestOptInOnly(unittest.TestCase):
    def test_pack_for_file_hides_swift_by_default(self):
        path = "/models/" + SWIFT_FILE
        self.assertIsNone(basalt.pack_for_file(path))
        pack = basalt.pack_for_file(path, include_swift=True)
        self.assertEqual(pack["id"], "swift-qwen4-35b-a3b-nvfp4")

    def test_launch_plan_refuses_swift_without_opt_in(self):
        with self.assertRaises(ValueError) as ctx:
            basalt.launch_plan("/models/" + SWIFT_FILE,
                               log_dir="/var/log/saint-p31e",
                               mounts_text=MOUNTS_DISK,
                               total_ram_mib=15078)
        self.assertIn("opt-in", str(ctx.exception))
        self.assertIn("different model, changes output",
                      str(ctx.exception))

    def test_launch_plan_allows_swift_with_opt_in(self):
        plan = basalt.launch_plan("/models/" + SWIFT_FILE,
                                  log_dir="/var/log/saint-p31e",
                                  mounts_text=MOUNTS_DISK,
                                  total_ram_mib=15078,
                                  allow_swift=True)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["label"], "different model, changes output")
        self.assertTrue(plan["opt_in"])
        self.assertIn("serve /models/" + SWIFT_FILE,
                      " ".join(plan["argv"]))
        # no --spec 12: that lever was verified for the STQ 2.75 pack only
        self.assertNotIn("--spec", plan["serve_argv"])

    def test_verify_pack_swift_needs_opt_in(self):
        path = "/models/" + SWIFT_FILE
        out = basalt.verify_pack(path, hash_fn=lambda p: "x" * 64)
        self.assertFalse(out["known"])
        out = basalt.verify_pack(path, hash_fn=lambda p: "x" * 64,
                                 include_swift=True)
        self.assertTrue(out["known"])
        self.assertEqual(out["status"], "mismatch")
        out = basalt.verify_pack(
            path, hash_fn=lambda p: basalt.SWIFT_PACK["sha256"],
            include_swift=True)
        self.assertEqual(out["status"], "match")

    def test_recommender_hides_swift_by_default(self):
        rows = er.advice_rows(
            LAPLACE, {"file_name": "Qwen4-35B-A3B-Q4_K_M.gguf"})
        row = next(r for r in rows if r["id"] == "basalt-packs")
        self.assertNotIn("Swift-Qwen4-35B-A3B NVFP4 pack",
                         row["numbers"])
        self.assertNotIn("317.95", row["numbers"])

    def test_recommender_shows_swift_on_opt_in(self):
        rows = er.advice_rows(
            LAPLACE, {"file_name": "Qwen4-35B-A3B-Q4_K_M.gguf"},
            include_swift=True)
        row = next(r for r in rows if r["id"] == "basalt-packs")
        self.assertIn("317.95", row["numbers"])
        self.assertIn("opt-in; different model, changes output",
                      row["numbers"])
        self.assertIn("time to answer 1.545 s median", row["numbers"])
        # the stock rows keep their top-1 figures
        self.assertIn("93.7", row["numbers"])


class TestGuidedStartOptIn(unittest.TestCase):
    def _deps(self, models, hw):
        from saint_observer import find_models
        scan = find_models.ScanResult(models=models, notes=[],
                                      hardware=dict(hw))
        return guided_start.Deps(
            hardware=dict(hw), scan_fn=lambda dirs: scan,
            recommend_fn=lambda machine, model: {"engine_rows": [],
                                                 "not_installed": []},
            cpu_fn=lambda: {}, has_tty=lambda: False,
            clock=lambda: ("20261215-000000", "2026-12-15T00:00:00Z"))

    def _models(self):
        from saint_observer import find_models

        def m(name, gib, fmt="gguf"):
            return find_models.FoundModel(
                path="/models/" + name, size_bytes=int(gib * (1 << 30)),
                format=fmt, source="models-dir", label=name,
                fit={"verdict": "fits-gpu", "reason": "fake"},
                lay=find_models.format_lay(fmt))
        return [m("Qwen4-35B-A3B-Q4_K_M.gguf", 20.0),
                m(SWIFT_FILE, 32.0, fmt="basalt")]

    HW = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti",
          "vram_total_mib": 16311.0, "vram_free_mib": 15000.0,
          "compute_cap": "12.0", "gpu_arch": "Blackwell",
          "ram_total_mib": 15078.0, "ram_free_mib": 9000.0,
          "tmpfs_ram_bytes": None, "notes": []}

    def test_swift_launch_skipped_without_opt_in(self):
        # only the Swift pack is on disk; without --swift the launch
        # line cannot be sketched for it
        plan = guided_start.build_plan(
            model="/models/Qwen4-35B-A3B-Q4_K_M.gguf",
            deps=self._deps(self._models(), self.HW))
        row = next(a for a in plan.actions
                   if a["id"] == "evidence-basalt-packs")
        command = row.get("command") or ""
        self.assertNotIn(SWIFT_FILE, command)

    def test_swift_launch_shown_with_opt_in(self):
        plan = guided_start.build_plan(
            model="/models/Qwen4-35B-A3B-Q4_K_M.gguf",
            deps=self._deps(self._models(), self.HW),
            swift_opt_in=True)
        row = next(a for a in plan.actions
                   if a["id"] == "evidence-basalt-packs")
        command = row.get("command") or ""
        self.assertIn("serve /models/" + SWIFT_FILE, command)
        self.assertIn("MemoryMax=13G", command)
        numbers = row.get("expert") or ""
        self.assertIn("317.95", numbers)


class TestMeasuredNumbersAndText(unittest.TestCase):
    def test_findings_rows_carry_the_window_numbers(self):
        by_id = {r["id"]: r for r in uf.BASALT_ROWS}
        swift = by_id["swift-qwen4-35b-a3b-nvfp4"]
        stock = by_id["qwen4-35b-a3b-nvfp4-samewindow"]
        self.assertEqual(swift["svgjs_tps"], 317.95)
        self.assertEqual(stock["svgjs_tps"], 311.85)
        self.assertEqual(swift["tta_median_s"], 1.545)
        self.assertEqual(stock["tta_median_s"], 1.81)
        self.assertIn("22/24", swift["note"])
        self.assertIn("21/24", swift["note"])
        self.assertIn("4", swift["note"])      # 4 refusals out of 4, both
        self.assertIn("1.08", swift["note"])
        text = uf.render_text()
        self.assertIn("317.95", text)
        self.assertIn("time to answer 1.545 s median (30 runs)", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_swift_lay_complete(self):
        lay = hints.lay("hint:swift_pack")
        self.assertIsNotNone(lay)
        for field in ("what", "pros", "cons", "who"):
            self.assertGreater(len(lay[field]), 24)
            self.assertNotIn("\u2014", lay[field])
            self.assertNotIn("\u2013", lay[field])
        self.assertIn("opt-in", lay["what"])
        self.assertIn("1.08x", lay["pros"])
        self.assertEqual(hints.lay_problems(), [])


if __name__ == "__main__":
    unittest.main()
