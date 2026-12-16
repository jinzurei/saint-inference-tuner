"""P31-5 end-to-end cohesion test: the whole flow with fakes at the
system edges only (no GPU, no server, no real terminal).

  detect hardware -> the memory cap and slider data -> the auto-fit
  plan for an oversized looped MoE -> the engine and pack pick ->
  start --apply with an approval stub -> bench result parsing (time to
  a finished answer) -> findings -> diagnose -> the rollback path
  restores the prior state.

Every assertion checks that one stage's output feeds the next: the
saved memory setting is the MemoryMax of the launch argv, the auto-fit
split appears in the guided plan, the measured bench numbers feed the
diagnose evidence, and the diagnose revert brings the saved setting
back to the prior value with both directions in the change log.
"""
import io
import json
import os
import tempfile
import types
import unittest
from unittest import mock

from saint_observer import autofit, basalt_tune, diagnose, \
    engine_recommender, find_models, guided_start, memory_cap, \
    statelog, time_to_answer, update2_findings

GIB = float(1 << 30)

# Step 1: the detected hardware (a Laplace-shaped fake; the real probe
# functions are read-only and injectable everywhere they are used).
HW = {"gpu_name": "NVIDIA GeForce RTX 5060 Ti", "vram_total_mib": 16311.0,
      "vram_free_mib": 15000.0, "compute_cap": "12.0",
      "gpu_arch": "Blackwell", "power_limit_w": 180.0,
      "power_default_limit_w": 180.0, "pcie_gen": 4, "pcie_width": 8,
      "ram_total_mib": 15078.0, "ram_free_mib": 11238.0,
      "tmpfs_ram_bytes": None, "notes": []}

MACHINE = {"gpu_name": HW["gpu_name"], "vram_mb": HW["vram_total_mib"],
           "ram_mb": HW["ram_total_mib"], "compute_cap": "12.0",
           "gpu_arch": "Blackwell", "pcie_gen": 4, "pcie_width": 8,
           "platform": "linux"}

MEMINFO = ("MemTotal:       %d kB\nMemAvailable:   %d kB\n"
           "Shmem:          102400 kB\nSwapTotal:      8388608 kB\n"
           "SwapFree:       8388608 kB\n" % (15078 * 1024, 11238 * 1024))

SWAPS_ZRAM = ("Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
              "/dev/zram0                              partition\t8388608\t0\t-2\n")

GGUF = "Qwen4-35B-A3B-Q4_K_M.gguf"
PACK = "Qwen4-35B-A3B-NVFP4.basalt"


def oversized_facts(models_dir):
    """A MoE GGUF bigger than the card plus the memory setting: 48
    layers x 0.55 GiB of experts = 26.4 GiB plus 2.5 GiB of other
    weights, against 15.9 GiB of VRAM."""
    return {"name": GGUF, "path": os.path.join(models_dir, GGUF),
            "file_bytes": int(28.9 * GIB), "other_bytes": 2.5 * GIB,
            "layers": [{"index": i, "expert_bytes": int(0.55 * GIB),
                        "passes": 1} for i in range(48)],
            "looped": False,
            "loop": {"start": None, "end": None, "count": None},
            "kv": {"layers": 48, "kv_heads": 4, "head_dim": 128,
                   "guessed": False}}


def _model(name, gib, fmt, verdict, models_dir):
    return find_models.FoundModel(
        path=os.path.join(models_dir, name), size_bytes=int(gib * GIB),
        format=fmt,
        source="models-dir", label=name,
        fit={"verdict": verdict, "reason": "fake"},
        lay=find_models.format_lay(fmt))


def fake_bench_responses():
    """Three OpenAI-style chat responses (two seeds plus a greedy run),
    each with reasoning_content and exact reasoning token counts."""
    def make(wall, prompt_ms, predicted_ms, reasoning, answer,
             reasoning_tokens, completion_tokens):
        return {"wall_s": wall,
                "resp": {"choices": [{"message": {
                    "content": answer, "reasoning_content": reasoning}}],
                    "usage": {"completion_tokens": completion_tokens,
                              "completion_tokens_details": {
                                  "reasoning_tokens": reasoning_tokens}},
                    "timings": {"prompt_ms": prompt_ms,
                                "predicted_ms": predicted_ms}}}
    return [make(1.6, 400, 1100, "t" * 400, "a" * 400, 100, 290),
            make(1.8, 420, 1300, "t" * 480, "a" * 400, 120, 340),
            make(1.5, 380, 1000, "t" * 360, "a" * 380, 90, 275)]


class TestEndToEndFlow(unittest.TestCase):
    def setUp(self):
        worktree = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.dir = tempfile.mkdtemp(prefix="p31-e2e-", dir=worktree)
        self.models_dir = os.path.join(self.dir, "models")
        os.mkdir(self.models_dir)
        self._env = mock.patch.dict(os.environ,
                                    {"SAINT_STATE_DIR": self.dir,
                                     "SAINT_MEMORY_CAP_GIB": ""})
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_the_whole_flow(self):
        # ---- 2. the memory cap and the slider data ------------------
        snap = memory_cap.machine_memory(
            meminfo_text=MEMINFO, tmpfs_used_bytes=0,
            swaps_text=SWAPS_ZRAM, sys_block_names=["zram0"],
            vram_total_mib=HW["vram_total_mib"], vram_used_mib=1311)
        io_mem = memory_cap.MemoryIo(
            snapshot=snap, state_dir=self.dir, has_tty=lambda: True,
            ask=lambda prompt: "y\n", environ={})
        view = memory_cap.memory_view(io_mem)
        self.assertEqual(view["slider"]["min_gib"], 4.0)
        self.assertEqual(view["slider"]["max_gib"], 14.0)   # hard ceiling
        self.assertEqual(view["recommended_gib"], 13.0)
        labels = [s["label"] for s in view["segments"]]
        self.assertEqual(labels, ["system and apps", "Saint can use",
                                  "kept free for your desktop"])
        # the user picks 12.5 GiB; the approval stub answers y
        out = io.StringIO()
        rc = memory_cap.cmd_memory(
            types.SimpleNamespace(set_gib=12.5, reset=False, model=None,
                                  json=False),
            out=out, err=io.StringIO(), io=io_mem)
        self.assertEqual(rc, 0)
        saved = memory_cap.saved_setting_gib(self.dir)
        self.assertEqual(saved, 12.5)

        # ---- 3. the auto-fit plan for the oversized model -----------
        facts = oversized_facts(self.models_dir)
        plan = autofit.plan(facts, HW["vram_total_mib"],
                            saved, total_ram_mib=HW["ram_total_mib"])
        self.assertTrue(plan["fits"])
        self.assertIn("on the GPU", plan["split"])
        self.assertIn("on the CPU", plan["split"])
        # the saved setting reaches the launch argv as MemoryMax,
        # half-GiB exact (never rounded down)
        launch = autofit.launch_argv(plan["top"], plan["model"],
                                     HW["ram_total_mib"],
                                     saved_cap_gib=saved)
        self.assertIn("MemoryMax=12800M", launch["argv"])
        self.assertIn("llama-server", launch["argv"])
        self.assertIn("approval", launch["approval"])

        # ---- 4. the engine and pack pick ----------------------------
        rows = engine_recommender.advice_rows(
            MACHINE, {"file_name": GGUF}, available_files=[GGUF, PACK])
        ids = [r["id"] for r in rows]
        self.assertIn("basalt-packs", ids)
        basalt_row = next(r for r in rows if r["id"] == "basalt-packs")
        self.assertTrue(basalt_row["changes_output"])
        self.assertEqual(basalt_row["label"], "verified")
        self.assertNotIn("317.95", basalt_row["numbers"])  # Swift opt-in

        # ---- 5. start --apply with an approval stub -----------------
        models = [_model(GGUF, 20.0, "gguf", "too-big", self.models_dir),
                  _model(PACK, 30.0, "basalt", "fits-with-cpu-offload",
                         self.models_dir)]
        scan = find_models.ScanResult(models=models, notes=[],
                                      hardware=dict(HW))
        facts = oversized_facts(self.models_dir)

        def fake_autofit(chosen, hw, cap_gib):
            return autofit.plan(facts, hw["vram_total_mib"], cap_gib,
                                total_ram_mib=hw["ram_total_mib"])

        deps = guided_start.Deps(
            hardware=dict(HW), scan_fn=lambda dirs: scan,
            recommend_fn=lambda machine, model: {"engine_rows": [],
                                                 "not_installed": []},
            cpu_fn=lambda: {}, has_tty=lambda: False,
            clock=lambda: ("20261215-010000", "2026-12-15T01:00:00Z"),
            autofit_fn=fake_autofit)
        args = types.SimpleNamespace(
            dirs=None, model=os.path.join(self.models_dir, GGUF),
            expert=True, apply=True,
            yes=True, json=False, memory_cap_gib=None, state_dir=self.dir,
            swift=False)
        out = io.StringIO()
        rc = guided_start.run(args, out=out, err=io.StringIO(), deps=deps)
        self.assertEqual(rc, 0)
        profiles = os.path.join(self.dir, "profiles")
        names = os.listdir(profiles)
        self.assertEqual(len(names), 1)
        with open(os.path.join(profiles, names[0]),
                  encoding="utf-8") as f:
            profile = json.load(f)
        action_ids = [a["id"] for a in profile["actions"]]
        self.assertIn("autofit", action_ids)
        self.assertIn("evidence-basalt-packs", action_ids)
        # the auto-fit split appears in the plan, and the saved memory
        # setting is the MemoryMax of every printed launch scope
        text = out.getvalue()
        self.assertIn(plan["split"], text)
        basalt_action = next(a for a in profile["actions"]
                             if a["id"] == "evidence-basalt-packs")
        self.assertIn("MemoryMax=12800M", basalt_action["command"])
        self.assertIn("serve " + os.path.join(self.models_dir, PACK),
                      basalt_action["command"])

        # ---- 6. bench result parsing (time to a finished answer) ----
        records = [time_to_answer.from_openai_response(
            b["resp"], wall_s=b["wall_s"]) for b in fake_bench_responses()]
        median = time_to_answer.median_records(records)
        self.assertEqual(median["n"], 3)
        self.assertEqual(median["total_s"], 1.6)
        self.assertEqual(median["thinking_tokens"], 100)
        self.assertTrue(median["thinking_known"])
        line = time_to_answer.format_record(median)
        self.assertIn("time to a finished answer: 1.60 s", line)

        # ---- 7. findings show time to answer next to tok/s ----------
        ftext = update2_findings.render_text()
        self.assertIn("time to answer 1.545 s median (30 runs)", ftext)
        fjson = json.loads(update2_findings.as_json())
        swift = fjson["inkling_autofit"]
        self.assertEqual(swift["source"], "p31d-inkling-fit-20261214-033040")
        rows = {r["id"]: r for r in fjson["basalt_rows"]}
        self.assertEqual(rows["swift-qwen4-35b-a3b-nvfp4"]["tta_median_s"],
                         1.545)

        # ---- 8. diagnose on the measured evidence -------------------
        measured_tps = median["decode_tps"]
        evidence = {"cap_gib": memory_cap.saved_setting_gib(self.dir),
                    "total_ram_mib": HW["ram_total_mib"],
                    "vram_total_mib": HW["vram_total_mib"],
                    "cgroup_peak_gib": 11.6, "experts_ssd_gib": 0.1,
                    "kv_type": "int8",
                    "thinking_share": median["thinking_share"],
                    "tmpfs_held_gib": snap["tmpfs_held_gib"],
                    "current_tps": measured_tps}
        self.assertEqual(evidence["cap_gib"], 12.5)
        findings = diagnose.diagnose(evidence)
        # 12.5 is under the recommended 13, so the cap finding names it
        low = [f for f in findings if f["id"] == "memory_cap_low"]
        self.assertEqual(len(low), 1)
        self.assertEqual(low[0]["fix"]["detail"], {"set_gib": 14.0})
        # the thinking share from the parsed bench stays quiet
        self.assertEqual([f for f in findings
                          if f["id"] == "thinking_bloat"], [])

        # apply the fix: approval stub y, re-measure says better
        io_diag = diagnose.DiagnoseIo(
            state_dir=self.dir, has_tty=lambda: True,
            ask=lambda prompt: "y\n",
            measure=lambda cap: measured_tps + 40.0)
        lines = []
        result = diagnose.apply_fix(low[0], evidence, io_diag, lines)
        self.assertTrue(result["applied"])
        self.assertTrue(result["kept"])
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 14.0)

        # ---- 9. the rollback path restores the prior state ----------
        evidence2 = dict(evidence, cap_gib=14.0)
        low2 = [f for f in diagnose.diagnose(evidence2)
                if f["id"] == "memory_pressure"]
        self.assertEqual(low2, [])      # 14 GiB measured safe, no fire
        # re-apply the same fix family, this time the re-measure says
        # worse, so diagnose reverts by itself to the prior setting
        evidence3 = dict(evidence, cap_gib=14.0)
        fix_back = {"id": "manual", "title": "t",
                    "evidence": [], "advice": diagnose.ADVICE_ONLY,
                    "fix": {"kind": "memory_cap", "summary": "s",
                            "estimated_gain": None,
                            "changes_output": False,
                            "detail": {"set_gib": 13.5}},
                    "lay": None}
        io_worse = diagnose.DiagnoseIo(
            state_dir=self.dir, has_tty=lambda: True,
            ask=lambda prompt: "y\n",
            measure=lambda cap: measured_tps - 100.0)
        lines = []
        result = diagnose.apply_fix(fix_back, evidence3, io_worse, lines)
        self.assertTrue(result["applied"])
        self.assertTrue(result["reverted"])
        # the prior state (the 14.0 setting) is restored
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 14.0)
        # and the change log shows every step, old and new values
        with open(memory_cap.setting_log_path(self.dir),
                  encoding="utf-8") as f:
            events = [json.loads(x) for x in f if x.strip()]
        kinds = [e["event"] for e in events]
        self.assertEqual(kinds, ["memory-cap-set",
                                 "memory-cap-diagnose-fix",
                                 "memory-cap-diagnose-fix",
                                 "memory-cap-diagnose-revert"])
        self.assertEqual(events[0]["new_cap_gib"], 12.5)
        self.assertEqual(events[1]["old_cap_gib"], 12.5)
        self.assertEqual(events[1]["new_cap_gib"], 14.0)
        self.assertEqual(events[3]["new_cap_gib"], 14.0)
        self.assertTrue(any("reverted by itself" in l for l in lines))

        # nothing under the state dir was ever deleted: every file the
        # flow wrote is still there
        self.assertTrue(os.path.exists(
            memory_cap.setting_path(self.dir)))
        self.assertTrue(os.path.exists(
            os.path.join(self.dir, "guided-start-audit.jsonl")))

    def test_tune_apply_launch_argv_rollback(self):
        """The Basalt knob flow: tune plan -> approve -> apply -> the
        launch argv contains the knob -> rollback restores auto."""
        from saint_observer.engines import basalt as basalt_engine

        # ---- tune plan with a fake runner (no GPU) ------------------
        def runner(overrides, rep):
            mult = 0.7 if overrides.get("adapt-swaps") == 256 else 1.0
            return {"tta_seconds": 2.0 * mult,
                    "tok_per_s": 300.0 / mult, "output_md5": "same"}
        proposal = basalt_tune.coordinate_descent(
            runner, knobs=["adapt-swaps"], reps=2)
        self.assertEqual(proposal["overrides"], {"adapt-swaps": 256})
        self.assertEqual(proposal["ranked_by"], basalt_tune.RANK_TTA)
        path = basalt_tune.write_proposal(proposal, state_dir=self.dir)
        self.assertTrue(os.path.exists(path))
        # advice only: nothing was saved by the sweep itself
        self.assertEqual(basalt_tune.saved_knobs(self.dir), {})

        # ---- approve and apply (approval stub answers y) ------------
        io_tune = basalt_tune.TuneIo(
            state_dir=self.dir, has_tty=lambda: True,
            ask=lambda prompt: "y\n",
            measure=lambda ov: {"tta_seconds": 1.4, "tok_per_s": 420.0})
        lines = []
        result = basalt_tune.apply_proposal(proposal, io_tune, lines)
        self.assertTrue(result["applied"])
        self.assertTrue(result["kept"])
        self.assertEqual(basalt_tune.saved_knobs(self.dir),
                         {"adapt-swaps": 256})

        # ---- the launch argv contains the knob ----------------------
        plan = basalt_engine.launch_plan(
            "/models/Qwen4-35B-A3B-NVFP4.basalt", log_dir=self.dir,
            total_ram_mib=HW["ram_total_mib"], saved_cap_gib=12.5,
            mounts_text="", knobs=basalt_tune.saved_knobs(self.dir))
        serve = plan["serve_argv"]
        self.assertIn("--adapt-swaps", serve)
        self.assertEqual(serve[serve.index("--adapt-swaps") + 1], "256")
        self.assertIn("MemoryMax=12800M", plan["argv"])

        # ---- rollback restores auto ---------------------------------
        basalt_tune.save_knob("adapt-swaps", None, 256,
                              state_dir=self.dir, via="reset")
        self.assertEqual(basalt_tune.saved_knobs(self.dir),
                         {"adapt-swaps": None})
        plan2 = basalt_engine.launch_plan(
            "/models/Qwen4-35B-A3B-NVFP4.basalt", log_dir=self.dir,
            total_ram_mib=HW["ram_total_mib"], saved_cap_gib=12.5,
            mounts_text="", knobs=basalt_tune.saved_knobs(self.dir))
        self.assertNotIn("--adapt-swaps", plan2["serve_argv"])
        with open(basalt_tune.knob_log_path(self.dir),
                  encoding="utf-8") as f:
            events = [json.loads(x) for x in f if x.strip()]
        self.assertEqual([e["event"] for e in events],
                         ["basalt-knob-tune-apply", "basalt-knob-reset"])
        self.assertEqual(events[0]["new_value"], 256)
        self.assertIsNone(events[1]["new_value"])


if __name__ == "__main__":
    unittest.main()
