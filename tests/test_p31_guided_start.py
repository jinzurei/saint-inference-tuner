"""P31 tests: the guided start carries the new hardware header and the
verified evidence rows (near optimal, moe-cache warning, Basalt with the
capped launch line, same-family draft)."""
import unittest

from saint_observer import find_models, guided_start

HW = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_total_mib": 16311.0,
      "vram_free_mib": 15000.0, "compute_cap": "12.0",
      "gpu_arch": "Blackwell", "power_limit_w": 180.0,
      "power_default_limit_w": 180.0, "pcie_gen": 4, "pcie_width": 8,
      "ram_total_mib": 15000.0, "ram_free_mib": 9000.0,
      "tmpfs_ram_bytes": None, "notes": []}

TOPO = {"logical_cpus": 16, "physical_cores": 8, "p_cores": 8,
        "e_cores": 0, "is_hybrid": False, "p_cpus": list(range(8)),
        "e_cpus": [], "numa_nodes": ["0-15"], "source": "uniform",
        "model_name": "AMD Ryzen 7 9700X 8-Core Processor",
        "avx512": True, "avx512_vnni": True, "avx2": True}


def _model(name, size_gib, fmt="gguf"):
    return find_models.FoundModel(
        path="/models/" + name, size_bytes=int(size_gib * (1 << 30)),
        format=fmt, source="models-dir", label=name,
        fit={"verdict": "fits-gpu", "reason": "fake"},
        lay=find_models.format_lay(fmt))


def _deps(models, hw=None):
    scan = find_models.ScanResult(models=models, notes=[],
                                  hardware=dict(hw or HW))
    return guided_start.Deps(
        hardware=dict(hw or HW),
        scan_fn=lambda dirs: scan,
        recommend_fn=lambda machine, model: {"engine_rows": [],
                                             "not_installed": []},
        cpu_fn=lambda: dict(TOPO),
        has_tty=lambda: False,
        clock=lambda: ("20261214-000000", "2026-12-14T00:00:00Z"))


class TestHardwareHeader(unittest.TestCase):
    def test_header_shows_all_facts(self):
        plan = guided_start.build_plan(deps=_deps([_model("Qwen3-8B-Q4_K_M.gguf", 4.7)]))
        text = guided_start.render_text(plan, expert=True)
        self.assertIn("Blackwell (compute capability 12.0, sm_120)", text)
        self.assertIn("power limit 180 W (default 180 W)", text)
        self.assertIn("PCIe gen 4 x8", text)
        self.assertIn("15.9 GiB VRAM", text)
        self.assertIn("14.6 GiB total, 8.8 GiB available", text)
        self.assertIn("AMD Ryzen 7 9700X 8-Core Processor", text)
        self.assertIn("8 performance cores (16 threads)", text)
        self.assertIn("AVX-512 + AVX-512 VNNI", text)


class TestEvidenceActions(unittest.TestCase):
    def test_near_optimal_and_warning_for_qwen3_30b(self):
        plan = guided_start.build_plan(
            deps=_deps([_model("Qwen3-30B-A3B-Q3_K_S.gguf", 12.4)]))
        ids = [a["id"] for a in plan.actions]
        self.assertIn("evidence-already-near-optimal", ids)
        self.assertIn("evidence-moe-cache-mib-warning", ids)
        near = next(a for a in plan.actions
                    if a["id"] == "evidence-already-near-optimal")
        self.assertEqual(near["label"], "verified")
        self.assertIn("already near optimal", near["title"])
        for field in ("what", "pros", "cons", "who"):
            self.assertTrue(near.get(field))

    def test_basalt_action_with_capped_launch(self):
        models = [_model("Qwen4-35B-A3B-Q4_K_M.gguf", 20.0),
                  _model("Qwen4-35B-A3B-NVFP4.basalt", 30.0, fmt="basalt")]
        # force the GGUF to be the chosen model
        deps = _deps(models)
        plan = guided_start.build_plan(
            model="/models/Qwen4-35B-A3B-Q4_K_M.gguf", deps=deps)
        ids = [a["id"] for a in plan.actions]
        self.assertIn("evidence-basalt-packs", ids)
        row = next(a for a in plan.actions
                   if a["id"] == "evidence-basalt-packs")
        self.assertTrue(row.get("changes_output"))
        command = row.get("command") or ""
        self.assertIn("systemd-run --user --scope", command)
        # the fake hardware reports 15000 MiB of RAM, so the scaled cap
        # is floor(15000/1024 - 1.5) = 13 GiB
        self.assertIn("MemoryMax=13G", command)
        self.assertIn("memory cap 13 GiB", command)
        self.assertIn("ManagedOOMMemoryPressure=kill", command)
        self.assertNotIn("MemoryHigh", command)
        self.assertIn("serve /models/Qwen4-35B-A3B-NVFP4.basalt", command)
        self.assertIn("sha256 check", command)
        self.assertIn("log file:", command)

    def test_basalt_launch_honors_memory_cap_override(self):
        models = [_model("Qwen4-35B-A3B-Q4_K_M.gguf", 20.0),
                  _model("Qwen4-35B-A3B-NVFP4.basalt", 30.0, fmt="basalt")]
        deps = _deps(models)
        plan = guided_start.build_plan(
            model="/models/Qwen4-35B-A3B-Q4_K_M.gguf", deps=deps,
            memory_cap_gib=11)
        row = next(a for a in plan.actions
                   if a["id"] == "evidence-basalt-packs")
        command = row.get("command") or ""
        self.assertIn("MemoryMax=11G", command)
        self.assertIn("memory cap 11 GiB", command)
        self.assertIn("--memory-cap-gib", command)

    def test_basalt_launch_refuses_too_large_override(self):
        models = [_model("Qwen4-35B-A3B-Q4_K_M.gguf", 20.0),
                  _model("Qwen4-35B-A3B-NVFP4.basalt", 30.0, fmt="basalt")]
        # Laplace hardware: 15078 MiB (14.72 GiB), so the hard ceiling is
        # 14.0 (total RAM minus 0.5 GiB, floored to 0.5): 14G is accepted
        # and 15G is refused (the command cannot be sketched and the plan
        # carries a note instead).
        hw = dict(HW, ram_total_mib=15078.0, ram_free_mib=9000.0)
        plan = guided_start.build_plan(
            model="/models/Qwen4-35B-A3B-Q4_K_M.gguf", deps=_deps(models, hw),
            memory_cap_gib=14)
        row = next(a for a in plan.actions
                   if a["id"] == "evidence-basalt-packs")
        command = row.get("command") or ""
        self.assertIn("MemoryMax=14G", command)
        self.assertIn("memory cap 14 GiB", command)
        self.assertIn("desktop may slow down or swap", command)

        plan = guided_start.build_plan(
            model="/models/Qwen4-35B-A3B-Q4_K_M.gguf", deps=_deps(models, hw),
            memory_cap_gib=15)
        row = next(a for a in plan.actions
                   if a["id"] == "evidence-basalt-packs")
        self.assertIsNone(row.get("command"))
        self.assertTrue(any("launch plan could not be sketched" in n
                            for n in plan.notes))

    def test_draft_action_for_dense_pair(self):
        models = [_model("Qwen3-8B-Q4_K_M.gguf", 4.7),
                  _model("Qwen3-0.6B-Q8_0.gguf", 0.6)]
        plan = guided_start.build_plan(deps=_deps(models))
        ids = [a["id"] for a in plan.actions]
        self.assertIn("evidence-same-family-draft", ids)
        row = next(a for a in plan.actions
                   if a["id"] == "evidence-same-family-draft")
        self.assertEqual(row["label"], "verified")
        self.assertIn("-md Qwen3-0.6B-Q8_0.gguf", row["command"])
        text = guided_start.render_text(plan, expert=True)
        self.assertIn("[verified]", text)

    def test_render_marks_changes_output(self):
        models = [_model("Qwen4-35B-A3B-Q4_K_M.gguf", 20.0)]
        deps = _deps(models)
        plan = guided_start.build_plan(
            model="/models/Qwen4-35B-A3B-Q4_K_M.gguf", deps=deps)
        text = guided_start.render_text(plan, expert=True)
        self.assertIn("(changes output)", text)


if __name__ == "__main__":
    unittest.main()
