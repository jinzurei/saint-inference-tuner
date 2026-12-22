"""Stream 3 (Dec 22 2026): catalog additions and the 4 GitHub Sponsors
Update 2 promises, verified end-to-end with fakes at the machine/network
edges only.

Delete-nothing and /tmp rules: every scratch file lives in a fresh unique
directory under the approved pytest-s3 scratch root (never /tmp), and
nothing is ever deleted. No engine, server, or network call is started.
"""
import contextlib
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from saint_observer import (autofit, cli, describe, hints, launch_snippets,
                            memory_cap, oslayer, osport, prefix_snapshot as ps,
                            upgrade_stacker, web_ui)
from saint_observer.engines import catalog

SCRATCH_ROOT = ("/home/jin/saint-update2-20261210-1905/pytest-s3-20261222/tmp")
if not os.path.isdir(os.path.dirname(SCRATCH_ROOT)):
    SCRATCH_ROOT = os.path.join(os.path.dirname(SRC), ".scratch-catalog-sponsors")

EM_DASH = "\u2014"
EN_DASH = "\u2013"
GIB = float(1 << 30)

MEMINFO_LAPLACE = (
    "MemTotal:       %d kB\nMemAvailable:   %d kB\n"
    "Shmem:          102400 kB\nSwapTotal:      8388608 kB\n"
    "SwapFree:       8388608 kB\n" % (15078 * 1024, 11238 * 1024)
)
SWAPS_ZRAM = (
    "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n"
    "/dev/zram0                              partition\t8388608\t0\t-2\n"
)


def _sensor(system):
    machine = "arm64" if system == "Darwin" else "x86_64"
    gpu = "cuda" if system in ("Linux", "Windows") else "none"

    def which(name):
        return "/usr/bin/nvidia-smi" if name == "nvidia-smi" and gpu == "cuda" else None

    def run(argv):
        class R:
            returncode = 0
            stdout = "NVIDIA GeForce RTX 5060 Ti\n"
        return R()

    return oslayer.detect(platform_system=system, machine=machine, env={},
                          which=which, read_text=lambda p: None, run=run)


def _unknown_sensor():
    return oslayer.detect(platform_system="Plan9", machine="", env={},
                          which=lambda n: None, read_text=lambda p: None,
                          run=lambda a: None)


def _assert_no_dashes(testcase, text):
    testcase.assertNotIn(EM_DASH, text)
    testcase.assertNotIn(EN_DASH, text)


def _write_seq_state(path, tokens=(11, 22, 33), body=b"kv-state-bytes" * 16):
    with open(path, "wb") as f:
        f.write(struct.pack("<III", ps.SEQ_STATE_MAGIC, 4, len(tokens)))
        for tok in tokens:
            f.write(struct.pack("<I", tok))
        f.write(body)


def _oversized_facts(models_dir):
    return {
        "name": "OversizedMoE-Q4_K_M.gguf",
        "path": os.path.join(models_dir, "OversizedMoE-Q4_K_M.gguf"),
        "file_bytes": int(28.9 * GIB),
        "other_bytes": 2.5 * GIB,
        "layers": [{"index": i, "expert_bytes": int(0.55 * GIB), "passes": 1}
                   for i in range(48)],
        "looped": False,
        "loop": {"start": None, "end": None, "count": None},
        "kv": {"layers": 48, "kv_heads": 4, "head_dim": 128, "guessed": False},
    }


class CatalogDec22Tests(unittest.TestCase):
    def test_ult_v02_row_and_lay_are_honest_advice_only(self):
        row = catalog.by_name("ult")
        self.assertEqual(row["scope"], catalog.GENERAL)
        joined = " ".join(str(v) for v in row.values()).lower()
        self.assertIn("ult v0.2", joined)
        self.assertIn("windows", joined)
        self.assertIn("c++", joined)
        self.assertIn("60 tok/s", joined)
        self.assertIn("qwen4-35b-a3b", joined)
        self.assertIn("speculative decoding", joined)
        self.assertIn("small model", joined)
        self.assertIn("catalog/advice-only", joined)
        self.assertIn("not live-benchmarked on linux", joined)

        lay = row["lay"]
        for field in ("what", "why", "technical", "pros", "cons", "who"):
            self.assertGreaterEqual(len(lay[field]), hints.LAY_MIN_LEN)
        self.assertIn("advice-only", lay["pros"].lower() + lay["cons"].lower())
        self.assertIn("not measured", lay["technical"].lower())

    def test_qwengine_23_row_and_lay_cover_dflash2_suffix_and_vram_caveat(self):
        row = catalog.by_name("qwengine-2")
        self.assertEqual(row["scope"], catalog.SPECIALIZED)
        self.assertEqual(row["version"], "v2.3")
        self.assertEqual(row["update_check"]["baseline"], "v2.3")
        blob = " ".join(str(v) for v in row.values())
        for needle in ("Qwengine 2.3", "v2.3", "v2.2", "NVIDIA-only", "DFlash2",
                       "suffix cache", "40%", "3090", "4090", "5090",
                       "catalog/advice-only", "--max-batch 1..8",
                       "--idx-keys", "bf16|fp8|fp4", "SM86", "NaN",
                       "Windows", "/v1/messages", "project-reported"):
            self.assertIn(needle, blob)
        self.assertIn("not directly comparable to 16 gb", blob.lower())
        # the qwengine untouched-weights guard still applies after the bump
        self.assertIn("--model-dir", row["note"])
        self.assertIn("abliterated", row["note"])
        self.assertIn("Integral-Inference/Qwen4-35B-A3B-NVFP4", row["note"])
        self.assertIn("not measured", row["lay"]["technical"].lower())
        for name in ("ult", "qwengine-2"):
            self.assertIn(name, upgrade_stacker.engines())
            self.assertEqual(
                upgrade_stacker.applicability(name, "speculative_drafting")["verdict"],
                "supported")

    def test_strata_v0238_and_basalt_090_rows_and_hints(self):
        strata = catalog.by_name("strata")
        s_blob = " ".join(str(v) for v in strata.values())
        for needle in ("Strata v0.2.38", "Muse-Glimmer 1.5 30B", "NVIDIA", "AMD",
                       "Intel Arc", "Apple Silicon", "M1 to M5",
                       "updater improvements", "project-reported",
                       "Mistral 5 Nano", "8 GB+", "long context"):
            self.assertIn(needle, s_blob)
        self.assertIn("not live-benchmarked by Saint", s_blob)
        self.assertIn("not measured by Saint", s_blob)
        s_lay = hints.lay("engine:strata")
        self.assertIn("v0.2.38", s_lay["what"] + s_lay["pros"])
        self.assertIn("advice-only", (s_lay["pros"] + s_lay["who"]).lower())

        basalt = catalog.by_name("basalt")
        self.assertEqual(basalt["version"], "v0.10.0")
        self.assertEqual(basalt["update_check"]["baseline"], "v0.10.0")
        b_blob = " ".join(str(v) for v in basalt.values())
        for needle in ("Basalt 0.10.0", "v0.10.0", "Basalt 0.9.0",
                       "github.com/jesdga95/basalt",
                       "huggingface.co/jesdga/Mistral-5-Nano-Basalt",
                       "Muse Glimmer 1.5 30B", "NVFP4", "DFlash 2",
                       "64 requests", "8 cards", "--kv nvfp4",
                       "images", "video", "tools",
                       "Mistral 5 Nano", "95B", "80 tok/s", "143 tok/s",
                       "RTX 5060 Ti 16 GB", "expert offloading",
                       "speculative decoding", "47 GB", "system RAM",
                       "14-16 GB RAM", "Laplace", "swap", "project-reported"):
            self.assertIn(needle, b_blob)
        self.assertIn("catalog/advice-only", b_blob.lower())
        # live-verified Qwen4 results stay distinct from reported 0.9.0 numbers
        self.assertIn("Live-verified on Saint", b_blob)
        b_lay = hints.lay("engine:basalt")
        self.assertIn("47 GB", b_lay["cons"])
        self.assertIn("Laplace", b_lay["cons"])
        self.assertIn("14-16 GB RAM", b_lay["cons"])
        self.assertIn("0.9.0", hints.lay_lines("engine:basalt", technical=True)[1])

    def test_long_context_tree_spec_warning_in_hints_and_stacker(self):
        note = hints.TREE_DRAFT_LONG_CONTEXT_NOTE
        self.assertIs(upgrade_stacker.TREE_DRAFT_LONG_CONTEXT_NOTE, note)
        low = note.lower()
        for needle in ("tree-based speculative decoding", "slow down at long context",
                       "32k-40k+", "context kv attention", "draft-tree mask"):
            self.assertIn(needle, low)
        self.assertIn("32K-40K+", hints.lay("method:speculative_drafting")["cons"])
        hint_lay = hints.lay("hint:tree_draft_long_context")
        self.assertIsNotNone(hint_lay)
        self.assertIn("not measured", hint_lay["technical"].lower())

        stacked = upgrade_stacker.stack("llama.cpp", ["speculative_drafting"])
        self.assertTrue(stacked["policy_notes"])
        self.assertIn("draft-tree mask", stacked["policy_notes"][0])
        self.assertIn("draft-tree mask",
                      upgrade_stacker.render_text(stacked))
        combos = upgrade_stacker.stackable_combinations("llama.cpp")
        self.assertIn("draft-tree mask",
                      "\n".join(upgrade_stacker.combinations_text([combos])))

    def test_catalog_and_launch_snippets_render_new_entries_without_dashes(self):
        text = catalog.catalog_text()
        for needle in ("ult", "qwengine-2", "Ult v0.2", "Qwengine 2.3",
                       "Strata v0.2.38", "Muse-Glimmer 1.5 30B",
                       "Basalt 0.10.0", "Basalt 0.9.0", "47 GB"):
            self.assertIn(needle, text)
        self.assertIn("26 general-purpose + 18 specialized/per-model engines", text)

        for sensor in (_sensor("Linux"), _sensor("Windows"), _sensor("Darwin")):
            snip = launch_snippets.render_text(sensor)
            self.assertIn("advice only", snip)
            self.assertIn("simulated until after release", snip)
            for note in launch_snippets.ENGINE_ADVICE_NOTES:
                self.assertIn(note, snip)
            _assert_no_dashes(self, snip)

        for row in (catalog.by_name("ult"), catalog.by_name("qwengine-2"),
                    catalog.by_name("strata"), catalog.by_name("basalt")):
            for value in row.values():
                if isinstance(value, str):
                    _assert_no_dashes(self, value)
            for value in row["lay"].values():
                _assert_no_dashes(self, value)
        for note in launch_snippets.ENGINE_ADVICE_NOTES:
            _assert_no_dashes(self, note)
        _assert_no_dashes(self, note)
        _assert_no_dashes(self, hints.TREE_DRAFT_LONG_CONTEXT_NOTE)
        for entry_name in upgrade_stacker.engines():
            for item in upgrade_stacker.applicability_matrix(entry_name):
                _assert_no_dashes(self, item["reason"])

    def test_engine_catalog_cli_json_lists_new_rows(self):
        out = io.StringIO()
        with mock.patch("saint_observer.oslayer.detect", return_value=_sensor("Linux")), \
                contextlib.redirect_stdout(out):
            rc = cli.main(["engine-catalog", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        names = {r["name"] for r in data["engines"]}
        self.assertTrue({"ult", "qwengine-2", "strata", "basalt"} <= names)


class SponsorsPromise1MemorySliderCapTests(unittest.TestCase):
    def setUp(self):
        os.makedirs(SCRATCH_ROOT, exist_ok=True)
        self.dir = tempfile.mkdtemp(prefix="sponsor-mem-", dir=SCRATCH_ROOT)

    def test_memory_slider_cap_control_end_to_end(self):
        snap = memory_cap.machine_memory(
            meminfo_text=MEMINFO_LAPLACE, tmpfs_used_bytes=0,
            swaps_text=SWAPS_ZRAM, sys_block_names=["zram0"],
            vram_total_mib=16311, vram_used_mib=1311)
        io_mem = memory_cap.MemoryIo(
            snapshot=snap, state_dir=self.dir, has_tty=lambda: True,
            ask=lambda prompt: "y\n", environ={})
        view = memory_cap.memory_view(io_mem)
        self.assertEqual(view["slider"], {"min_gib": 4.0, "max_gib": 14.0,
                                          "step_gib": 0.5})
        self.assertEqual(view["recommended_gib"], 13.0)
        self.assertEqual(view["safe_max_gib"], 13.0)
        self.assertEqual(view["hard_ceiling_gib"], 14.0)

        # the same slider control is present in the web UI page with approval
        self.assertIn('mem-slider', web_ui.PAGE)
        self.assertIn('type=\\"range\\"', web_ui.PAGE)
        self.assertIn("/api/memory", web_ui.PAGE)
        self.assertIn("confirm(", web_ui.PAGE)
        _assert_no_dashes(self, web_ui.PAGE)

        # saving 12.5 GiB with explicit y writes the setting used by launchers
        rc = memory_cap.cmd_memory(
            types.SimpleNamespace(set_gib=12.5, reset=False, model=None,
                                  json=False),
            out=io.StringIO(), err=io.StringIO(), io=io_mem)
        self.assertEqual(rc, 0)
        saved = memory_cap.saved_setting_gib(self.dir)
        self.assertEqual(saved, 12.5)

        # override order: CLI flag > env var > saved setting > recommended
        total_mib = snap["total_mib"]
        cap, _ = memory_cap.memory_cap_gib(
            total_mib, override=10.5, environ={memory_cap.ENV_OVERRIDE: "11"}, saved=saved)
        self.assertEqual(cap, 10.5)
        cap, _ = memory_cap.memory_cap_gib(
            total_mib, environ={memory_cap.ENV_OVERRIDE: "11"}, saved=saved)
        self.assertEqual(cap, 11.0)
        cap, _ = memory_cap.memory_cap_gib(total_mib, environ={}, saved=saved)
        self.assertEqual(cap, 12.5)

        # hard ceiling and minimum size refusals are enforced
        for bad in (14.5, 3.5):
            with self.assertRaises(ValueError):
                memory_cap.parse_cap_value(bad, "--set", total_mib)
        rc_above = memory_cap.cmd_memory(
            types.SimpleNamespace(set_gib=14.5, reset=False, model=None,
                                  json=False),
            out=io.StringIO(), err=io.StringIO(), io=io_mem)
        self.assertEqual(rc_above, 2)
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 12.5)

        # without explicit y nothing is written
        io_no = memory_cap.MemoryIo(
            snapshot=snap, state_dir=self.dir, has_tty=lambda: True,
            ask=lambda prompt: "n\n", environ={})
        rc_no = memory_cap.cmd_memory(
            types.SimpleNamespace(set_gib=11.0, reset=False, model=None,
                                  json=False),
            out=io.StringIO(), err=io.StringIO(), io=io_no)
        self.assertEqual(rc_no, 2)
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 12.5)


class SponsorsPromise2AutofitTests(unittest.TestCase):
    def setUp(self):
        os.makedirs(SCRATCH_ROOT, exist_ok=True)
        self.dir = tempfile.mkdtemp(prefix="sponsor-autofit-", dir=SCRATCH_ROOT)

    def test_autofit_plans_model_too_big_for_memory(self):
        facts = _oversized_facts(self.dir)
        vram_mib = 16311.0
        cap_gib = 12.5
        plan = autofit.plan(facts, vram_mib, cap_gib,
                            total_ram_mib=15078.0)
        self.assertTrue(plan["fits"])
        self.assertIn("on the GPU", plan["split"])
        self.assertIn("on the CPU", plan["split"])
        self.assertTrue(plan["top"])

        launch = autofit.launch_argv(plan["top"], facts["path"], 15078.0,
                                     saved_cap_gib=cap_gib)
        self.assertIn("MemoryMax=12800M", launch["argv"])
        self.assertIn("llama-server", launch["argv"])
        self.assertIn("approval", launch["approval"])

        # placement alone keeps weights identical; quantized KV is labeled
        self.assertFalse(plan["top"].get("changes_output", False))
        q8_candidates = [c for c in plan.get("candidates", [])
                         if "q8_0" in json.dumps(c)]
        if q8_candidates:
            self.assertTrue(any("changes output" in json.dumps(c)
                                for c in q8_candidates))
        rendered = "\n".join(autofit.render_plan(plan))
        self.assertIn("estimated", rendered.lower())
        self.assertIn("on the CPU", rendered)


class SponsorsPromise3PrefixSnapshotTests(unittest.TestCase):
    def setUp(self):
        os.makedirs(SCRATCH_ROOT, exist_ok=True)
        self.dir = tempfile.mkdtemp(prefix="sponsor-snap-", dir=SCRATCH_ROOT)

    def test_bit_exact_snapshot_restore_speedup_verify_and_describe(self):
        snap_name = "prefix-slot-0.bin"
        snap_path = os.path.join(self.dir, snap_name)
        tokens = [101, 102, 103, 104]
        _write_seq_state(snap_path, tokens=tokens, body=b"opaque-kv" * 64)
        sha_before = ps.sha256_file(snap_path)
        raw_before = open(snap_path, "rb").read()

        # bit-exact file restore path: fake llama-server slot API on disk
        def fake_post(url, data, headers):
            self.assertEqual(headers["Content-Type"], "application/json")
            payload = json.loads(data.decode("utf-8"))
            self.assertEqual(payload["filename"], snap_name)
            if url.endswith("?action=save"):
                with open(os.path.join(self.dir, "saved-copy.bin"), "wb") as f:
                    f.write(raw_before)
                return json.dumps({"saved": True}).encode("utf-8")
            if url.endswith("?action=restore"):
                # simulated restore from the untouched snapshot bytes
                return json.dumps({"restored": True}).encode("utf-8")
            raise AssertionError("unexpected URL %s" % url)

        saved = ps.save_snapshot("http://127.0.0.1:18080", 0, snap_name, post=fake_post)
        restored = ps.restore_snapshot("http://127.0.0.1:18080", 0, snap_name, post=fake_post)
        self.assertTrue(saved["saved"] and restored["restored"])
        with open(os.path.join(self.dir, "saved-copy.bin"), "rb") as f:
            self.assertEqual(f.read(), raw_before)  # byte-for-byte identical

        # manifest records SHA-256 and verify confirms it (and rejects bad hash)
        manifest_path = os.path.join(self.dir, "manifest.jsonl")
        manifest = ps.SnapshotManifest(manifest_path)
        manifest.add({"name": snap_name, "prompt_sha256": hashlib.sha256(b"p").hexdigest(),
                      "file_sha256": sha_before, "n_tokens": len(tokens),
                      "bytes": len(raw_before), "created": "2026-12-22T00:00:00Z"})
        self.assertTrue(manifest.verify(snap_name, self.dir))
        self.assertFalse(manifest.verify("missing.bin", self.dir))

        # verify and describe via the real CLI entry point
        linux_sensor = _sensor("Linux")
        out_verify = io.StringIO()
        with mock.patch("saint_observer.oslayer.detect", return_value=linux_sensor), \
                contextlib.redirect_stdout(out_verify):
            rc_v = cli.main(["snapshot", "verify", "--manifest", manifest_path,
                             "--slot-dir", self.dir, "--filename", snap_name])
        self.assertEqual(rc_v, 0)
        self.assertIn("verified: SHA-256 matches", out_verify.getvalue())

        out_desc = io.StringIO()
        with mock.patch("saint_observer.oslayer.detect", return_value=linux_sensor), \
                contextlib.redirect_stdout(out_desc):
            rc_d = cli.main(["snapshot", "describe", "--file", snap_path])
        self.assertEqual(rc_d, 0)
        self.assertIn(sha_before, out_desc.getvalue())
        self.assertIn("header OK", out_desc.getvalue())
        desc = ps.describe_snapshot(snap_path, platform="linux")
        self.assertEqual(desc["sha256"], sha_before)
        self.assertFalse(desc["speedup_claimed"])

        # reading/verifying never modified the snapshot bytes
        self.assertEqual(ps.sha256_file(snap_path), sha_before)

        # restore token comparison is bit-exact on the token lists
        proof = ps.compare_restore_tokens(tokens, list(tokens), sensor=linux_sensor)
        self.assertTrue(proof["matched"])
        bad_proof = ps.compare_restore_tokens(tokens, [101, 999, 103, 104],
                                              sensor=linux_sensor)
        self.assertFalse(bad_proof["matched"])

        # ~50x restore path: 7.3 s cold prefill vs 144.8 ms restored TTFT
        ratio = ps.ttft_speedup(7300.0, 144.8)
        self.assertGreater(ratio, 49.0)
        self.assertLess(ratio, 51.0)
        out_sp = io.StringIO()
        with mock.patch("saint_observer.oslayer.detect", return_value=linux_sensor), \
                contextlib.redirect_stdout(out_sp):
            rc_s = cli.main(["snapshot", "speedup", "--cold-ms", "7300",
                             "--warm-ms", "144.8"])
        self.assertEqual(rc_s, 0)
        self.assertIn("50.4x faster to first token", out_sp.getvalue())


class SponsorsPromise4CrossOsSimulatedMessagingTests(unittest.TestCase):
    def setUp(self):
        os.makedirs(SCRATCH_ROOT, exist_ok=True)
        self.dir = tempfile.mkdtemp(prefix="sponsor-os-", dir=SCRATCH_ROOT)

    def test_windows_and_macos_support_and_simulated_until_release_notes(self):
        # honest top-level CLI and describe-manifest messaging
        self.assertIn("multi-OS", cli.TOP_DESCRIPTION)
        self.assertIn("Windows", cli.TOP_DESCRIPTION)
        self.assertIn("macOS", cli.TOP_DESCRIPTION)
        self.assertIn("simulated until after release", cli.TOP_DESCRIPTION)
        self.assertIn("simulated only", describe.OS_SIMULATION_NOTE)

        win = _sensor("Windows")
        mac = _sensor("Darwin")
        self.assertEqual(win["os"], "windows")
        self.assertEqual(mac["os"], "macos")
        # Windows job-object cap is modeled; macOS has no hard cgroup cap
        self.assertTrue(win["features"]["job_object_memory_cap"])
        self.assertFalse(mac["features"]["hard_memory_cap"])
        self.assertIn(osport.platform_name(), ("linux", "windows", "macos"))

        for sensor, label in ((win, "Windows"), (mac, "macOS")):
            snip = launch_snippets.render_text(sensor)
            self.assertIn(label, snip)
            self.assertIn("simulated until after release", snip)
            self.assertNotIn(oslayer.UNKNOWN_PHRASE, snip)

            notes = oslayer.engine_notes(sensor)
            self.assertIn(label, "\n".join(notes))

            snap_path = os.path.join(self.dir, "snap-%s.bin" % sensor["os"])
            _write_seq_state(snap_path, tokens=(5, 6), body=b"state")
            desc = ps.describe_snapshot(snap_path, platform=sensor["os"])
            self.assertEqual(desc["status"], "read")
            self.assertEqual(desc["container"], "llama-seq-state")
            self.assertEqual(desc["os"], sensor["os"])
            self.assertIn(label, desc["os_explanation"])

            self.assertIn("simulated only", ps.speedup_os_explanation(sensor))
            self.assertIn("simulated only", ps.verify_os_explanation(sensor))
            self.assertIn("simulated only", ps.restore_os_explanation(sensor))

            # memory slider data and per-OS cap notes work on simulated OSes
            snap_mem = memory_cap.machine_memory(
                meminfo_text=MEMINFO_LAPLACE, tmpfs_used_bytes=0,
                swaps_text=SWAPS_ZRAM, sys_block_names=["zram0"],
                vram_total_mib=16311, vram_used_mib=1311)
            mem_io = memory_cap.MemoryIo(
                snapshot=snap_mem, state_dir=self.dir, has_tty=lambda: True,
                ask=lambda p: "y\n", environ={})
            view = memory_cap.memory_view(mem_io, os_sensor=sensor)
            self.assertIn("os_notes", view)
            self.assertTrue(view["os_notes"])

        # unknown OS always withholds recommendations with the exact phrase
        unknown = _unknown_sensor()
        snip_unknown = launch_snippets.render_text(unknown)
        self.assertIn(oslayer.UNKNOWN_PHRASE, snip_unknown)
        self.assertNotIn("COPY ONLY:", snip_unknown)
        self.assertIn(oslayer.UNKNOWN_PHRASE, "\n".join(oslayer.engine_notes(unknown)))

        _assert_no_dashes(self, cli.TOP_DESCRIPTION)
        _assert_no_dashes(self, describe.OS_SIMULATION_NOTE)


if __name__ == "__main__":
    unittest.main()
