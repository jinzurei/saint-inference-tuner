"""P31 tests: the new findings rows (Basalt table, draft, near optimal,
moe-cache warning, measured hardware), the web UI advice rows, the lay
text rules and the release notes section."""
import json
import os
import unittest

from saint_observer import hints, update2_findings as uf, web_ui


class TestFindingsTables(unittest.TestCase):
    def test_basalt_table_is_the_single_place(self):
        self.assertEqual(len(uf.BASALT_ROWS), 11)
        ids = [r["id"] for r in uf.BASALT_ROWS]
        self.assertEqual(ids, ["swift-qwen4-35b-a3b-nvfp4",
                               "qwen4-35b-a3b-nvfp4-samewindow",
                               "qwen4-35b-a3b-nvfp4-cap14g-ramreserve512",
                               "qwen4-35b-a3b-nvfp4-cap14g",
                               "qwen4-35b-a3b-nvfp4-cap13g5",
                               "qwen4-35b-a3b-nvfp4-cap13g",
                               "qwen4-35b-a3b-nvfp4-cap10g",
                               "qwen4-35b-a3b-nvfp4-prereboot",
                               "qwen4-35b-a3b-stq-3.0",
                               "qwen4-35b-a3b-stq-2.75",
                               "qwen4-35b-a3b-stq-2.75-spec12"])
        for row in uf.BASALT_ROWS:
            self.assertTrue(row["changes_output"])
            self.assertIn("verified", row["verified"])
            self.assertTrue(row["source"])
            if row.get("top1_pct") is not None:
                self.assertGreater(row["top1_pct"], 0)
        # the Swift row is opt-in (a different model) and carries the
        # same-window time-to-answer pair
        swift = uf.BASALT_ROWS[0]
        self.assertTrue(swift["opt_in"])
        self.assertTrue(swift["different_model"])
        self.assertIsNone(swift["top1_pct"])
        self.assertEqual(swift["tta_median_s"], 1.545)
        same = uf.BASALT_ROWS[1]
        self.assertEqual(same["tta_median_s"], 1.81)
        self.assertEqual(same["top1_pct"], 93.7)

    def test_basalt_postreboot_numbers(self):
        by_id = {r["id"]: r for r in uf.BASALT_ROWS}
        cap13 = by_id["qwen4-35b-a3b-nvfp4-cap13g"]
        self.assertEqual(cap13["svgjs_tps"], 276.05)
        self.assertEqual(cap13["svgjs_best_tps"], 287.3)
        self.assertEqual(cap13["std_decode_tps"], 199.8)
        self.assertEqual(cap13["long_prefill_tps"], 1416.5)
        self.assertEqual(cap13["bench_struct_tps"], 387.0)
        self.assertEqual(cap13["cap_gib"], 13)
        self.assertEqual(cap13["cgroup_peak_gib"], 11.6)
        self.assertEqual(cap13["oom_kills"], 0)
        self.assertEqual(cap13["source"], "p31b-cap13g-20261214-025106")
        self.assertIsNone(cap13["community_decode_tps"])
        self.assertIn("community", cap13["note"])
        cap10 = by_id["qwen4-35b-a3b-nvfp4-cap10g"]
        self.assertEqual(cap10["svgjs_tps"], 211.25)
        self.assertEqual(cap10["cap_gib"], 10)
        self.assertEqual(cap10["source"], "p31-postreboot-20261214-021821")
        hist = by_id["qwen4-35b-a3b-nvfp4-prereboot"]
        self.assertEqual(hist["svgjs_tps"], 140.2)
        self.assertIn("Dec 12", hist["verified"])
        stq3 = by_id["qwen4-35b-a3b-stq-3.0"]
        self.assertEqual(stq3["svgjs_tps"], 273.7)
        self.assertEqual(stq3["community_decode_tps"], 267.2)
        self.assertIn("Dec 12", stq3["verified"])
        stq275 = by_id["qwen4-35b-a3b-stq-2.75"]
        self.assertEqual(stq275["svgjs_tps"], 322.5)
        self.assertEqual(stq275["top1_pct"], 90.0)
        self.assertIn("identical output", stq275["note"])

    def test_basalt_maxcap_rows(self):
        by_id = {r["id"]: r for r in uf.BASALT_ROWS}
        best = by_id["qwen4-35b-a3b-nvfp4-cap14g-ramreserve512"]
        self.assertEqual(best["svgjs_tps"], 288.7)
        self.assertEqual(best["svgjs_best_tps"], 301.8)
        self.assertEqual(best["cap_gib"], 14)
        self.assertEqual(best["cgroup_peak_gib"], 11.2)
        self.assertEqual(best["oom_kills"], 0)
        self.assertIn("--ram-reserve-mib 512", best["flags"])
        self.assertIn("p31c-maxcap-20261214-031416", best["source"])
        cap14 = by_id["qwen4-35b-a3b-nvfp4-cap14g"]
        self.assertEqual(cap14["svgjs_tps"], 281.95)
        self.assertEqual(cap14["svgjs_best_tps"], 293.6)
        self.assertEqual(cap14["cap_gib"], 14)
        cap13g5 = by_id["qwen4-35b-a3b-nvfp4-cap13g5"]
        self.assertEqual(cap13g5["svgjs_tps"], 240.4)
        self.assertEqual(cap13g5["cap_gib"], 13.5)
        spec12 = by_id["qwen4-35b-a3b-stq-2.75-spec12"]
        self.assertEqual(spec12["svgjs_tps"], 325.7)
        self.assertEqual(spec12["svgjs_best_tps"], 326.2)
        self.assertIn("--spec 12", spec12["flags"])
        self.assertIn("14 GiB", uf.BASALT_MAX_CAP_NOTE)
        self.assertIn("12.4 GiB", uf.BASALT_MAX_CAP_NOTE)

    def test_measured_hardware_rows_verified(self):
        by_id = {r["id"]: r for r in uf.LAPLACE_MEASURED_HARDWARE}
        self.assertEqual(by_id["ddr5-read"]["measured_gbs"], 55.3)
        self.assertEqual(by_id["pcie-h2d"]["measured_gbs"], 14.2)
        for row in uf.LAPLACE_MEASURED_HARDWARE:
            self.assertTrue(row["verified"])
            self.assertIn("p30", row["source"])

    def test_draft_and_near_optimal_rows(self):
        d = uf.QWEN3_DRAFT_ROW
        self.assertEqual(d["speedup_x"], 2.08)
        self.assertFalse(d["changes_output"])
        self.assertTrue(d["verified"])
        near = uf.NEAR_OPTIMAL_ROWS[0]
        self.assertEqual(near["verdict"], "already near optimal")
        self.assertEqual(near["ratio"], 0.99)

    def test_moe_cache_negative_row(self):
        m = uf.MOE_CACHE_MIB_ROWS
        self.assertEqual(m["cache_hit_pct"], 0.0)
        self.assertIn("never recommend", m["verdict"])
        self.assertTrue(m["verified"])

    def test_render_text_sections(self):
        text = uf.render_text()
        for needle in ("Basalt packs", "Same-family draft",
                       "Already near optimal", "--moe-cache-mib warning",
                       "Measured hardware bandwidths", "140.2", "276.05",
                       "322.5", "2.08", "288.7", "325.7",
                       "memory ceiling",
                       "already near optimal", "71.8"):
            self.assertIn(needle, text)
        # no em or en dashes in user-facing text
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_as_json_keys(self):
        data = json.loads(uf.as_json())
        for key in ("measured_hardware", "basalt_rows", "qwen3_draft",
                    "near_optimal", "moe_cache_mib"):
            self.assertIn(key, data)


class TestNearOptimalVerdict(unittest.TestCase):
    def test_near(self):
        v = uf.near_optimal_verdict(76.9, 75.9)
        self.assertTrue(v["near_optimal"])
        self.assertEqual(v["verdict"], "already near optimal")

    def test_real_gain(self):
        v = uf.near_optimal_verdict(50.0, 70.0)
        self.assertFalse(v["near_optimal"])
        self.assertEqual(v["verdict"], "tuning may help")

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            uf.near_optimal_verdict(0, 70.0)
        with self.assertRaises(ValueError):
            uf.near_optimal_verdict(50.0, "fast")


class TestLayCompleteness(unittest.TestCase):
    def test_new_hint_entries_complete(self):
        for key in ("hint:qwen3_draft", "hint:near_optimal",
                    "hint:basalt_packs", "hint:moe_cache_mib_warn",
                    "hint:measured_bandwidth", "control:memory",
                    "hint:memory_ceiling"):
            lay = hints.lay(key)
            self.assertIsNotNone(lay, key)
            for field in ("what", "pros", "cons", "who"):
                self.assertGreater(len(lay[field]), 24, "%s.%s" % (key, field))
                self.assertNotIn("\u2014", lay[field])
                self.assertNotIn("\u2013", lay[field])

    def test_lay_problems_empty(self):
        self.assertEqual(hints.lay_problems(), [])

    def test_basalt_engine_lay_no_longer_unmeasured(self):
        lay = hints.lay("engine:basalt")
        self.assertIn("276.05", lay["pros"])
        self.assertNotIn("not measured on this machine yet", lay["cons"])


class TestWebUiAdviceRows(unittest.TestCase):
    def test_rows_shape_and_labels(self):
        self.assertEqual(len(web_ui.ADVICE_ROWS), 7)
        for row in web_ui.ADVICE_ROWS:
            self.assertEqual(row["label"], "verified")
            self.assertIsInstance(row["changes_output"], bool)
            self.assertTrue(row["source"])
            self.assertNotIn("\u2014", row["text"])
            self.assertNotIn("\u2013", row["text"])
        basalt = [r for r in web_ui.ADVICE_ROWS if "Basalt" in r["title"]]
        self.assertEqual(len(basalt), 3)
        for row in basalt:
            self.assertTrue(row["changes_output"])
        by_title = {r["title"]: r for r in basalt}
        nvfp4 = by_title["Basalt NVFP4 pack of Qwen4-35B-A3B (Blackwell)"]
        self.assertIn("276.05", nvfp4["text"])
        self.assertEqual(nvfp4["source"], "p31b-cap13g-20261214-025106")
        stq275 = by_title["Basalt STQ 2.75-bit pack (all experts in VRAM)"]
        self.assertIn("322.5", stq275["text"])
        self.assertEqual(stq275["source"], "p31-postreboot-20261214-021821")
        stq3 = by_title["Basalt STQ 3.0-bit pack (all experts in VRAM)"]
        self.assertIn("273.7", stq3["text"])
        self.assertIn("Dec 12", stq3["text"])
        autofit = [r for r in web_ui.ADVICE_ROWS
                   if r["title"].startswith("Auto-fit")]
        self.assertEqual(len(autofit), 1)
        self.assertFalse(autofit[0]["changes_output"])
        self.assertIn("49.83", autofit[0]["text"])
        self.assertEqual(autofit[0]["source"],
                         "p31d-inkling-fit-20261214-033040")

    def test_benchmarks_table_has_the_time_to_answer_column(self):
        self.assertIn("<th>time to answer</th>", web_ui.PAGE)
        self.assertIn("not measured", web_ui.PAGE)

    def test_api_includes_advice_rows(self):
        import http.client
        deps = {"find_models": lambda: {"hardware": {}, "models": []},
                "plan": lambda: {"actions": []},
                "gpu_unlock": lambda: {"ok": True},
                "export": lambda m: {}}
        server = web_ui.make_server("127.0.0.1", 0, deps=deps)
        import threading
        t = threading.Thread(target=server.serve_forever,
                             kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1",
                                              server.server_address[1],
                                              timeout=5)
            conn.request("GET", "/api/benchmarks")
            body = conn.getresponse().read().decode("utf-8")
        finally:
            server.shutdown()
            server.server_close()
        data = json.loads(body)
        self.assertIn("advice_rows", data)
        self.assertEqual(len(data["advice_rows"]), 7)


class TestReleaseNotes(unittest.TestCase):
    def test_p31_section(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "docs", "notes", "RELEASE-NOTES-UPDATE-2.md"),
                  encoding="utf-8") as f:
            text = f.read()
        self.assertIn("Basalt support and better hardware detection",
                      text)
        self.assertIn("changes output", text)
        self.assertIn("already near optimal", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)


if __name__ == "__main__":
    unittest.main()
