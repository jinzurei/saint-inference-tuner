"""P31-5 tests: saint-tuner diagnose (diagnose.py). Each check fires on
fake evidence and stays quiet on clean evidence; --fix declines write
nothing, accept plus better keeps the change and logs it, accept plus
worse reverts by itself and logs both directions. No GPU is touched.
"""
import io
import json
import os
import tempfile
import types
import unittest

from saint_observer import diagnose, memory_cap

LAPLACE_MIB = 15078.0


def clean_evidence():
    """A healthy Laplace-like setup: nothing should fire."""
    return {"cap_gib": 13.0, "total_ram_mib": LAPLACE_MIB,
            "vram_total_mib": 16311.0,
            "cgroup_peak_gib": 11.6, "experts_ssd_gib": 0.1,
            "kv_type": "int8",
            "draft_acceptance": 0.79, "thinking_share": 0.3,
            "psi_full_avg10": 0.75, "swap_growth_gib": 0.0,
            "tmpfs_held_gib": 0.0, "current_tps": 276.05,
            "pack": "qwen4-35b-a3b-nvfp4"}


def find(findings, fid):
    return [f for f in findings if f["id"] == fid]


class TestChecksFireAndStayQuiet(unittest.TestCase):
    def test_clean_evidence_is_quiet(self):
        self.assertEqual(diagnose.diagnose(clean_evidence()), [])

    def test_experts_on_ssd(self):
        ev = dict(clean_evidence(), experts_ssd_gib=2.7, cap_gib=10.0,
                  cgroup_peak_gib=10.0, current_tps=211.25)
        hits = find(diagnose.diagnose(ev), "experts_on_ssd")
        self.assertEqual(len(hits), 1)
        f = hits[0]
        self.assertTrue(any("2.7 GiB" in e for e in f["evidence"]))
        self.assertEqual(f["fix"]["kind"], "memory_cap")
        self.assertEqual(f["fix"]["detail"], {"set_gib": 14.0})
        gain = f["fix"]["estimated_gain"]
        # the verified anchors: 10 GiB 211.25 -> 14 GiB 281.95
        self.assertEqual(gain["from_tps"], 211.25)
        self.assertEqual(gain["to_tps"], 281.95)

    def test_experts_on_ssd_without_cap_room_suggests_adapt_knobs(self):
        ev = dict(clean_evidence(), experts_ssd_gib=2.7, cap_gib=14.0)
        hits = find(diagnose.diagnose(ev), "experts_on_ssd")
        self.assertEqual(len(hits), 1)
        summary = hits[0]["fix"]["summary"]
        self.assertEqual(hits[0]["fix"]["kind"], "plan")
        self.assertIn("adapt-every", summary)
        self.assertIn("adapt-swaps", summary)
        self.assertIn("adapt-decay", summary)
        self.assertIn("vram-reserve-mib", summary)
        self.assertIn("saint-tuner tune basalt", summary)

    def test_experts_in_ram_suggests_adapt_knobs_and_vram_reserve(self):
        ev = dict(clean_evidence(), experts_ram_gib=5.7)
        hits = find(diagnose.diagnose(ev), "experts_in_ram")
        self.assertEqual(len(hits), 1)
        f = hits[0]
        self.assertTrue(any("5.7 GiB" in e for e in f["evidence"]))
        summary = f["fix"]["summary"]
        self.assertEqual(f["fix"]["kind"], "plan")
        self.assertIn("adapt-every", summary)
        self.assertIn("adapt-swaps", summary)
        self.assertIn("adapt-decay", summary)
        self.assertIn("vram-reserve-mib", summary)
        self.assertIn("saint-tuner tune basalt", summary)

    def test_experts_in_ram_quiet_when_the_ssd_finding_speaks(self):
        ev = dict(clean_evidence(), experts_ram_gib=5.7,
                  experts_ssd_gib=2.7, cap_gib=10.0, cgroup_peak_gib=10.0)
        self.assertEqual(find(diagnose.diagnose(ev), "experts_in_ram"),
                         [])
        self.assertEqual(len(find(diagnose.diagnose(ev),
                                  "experts_on_ssd")), 1)

    def test_low_acceptance_suggests_drafter_spec_suffix_draft(self):
        ev = dict(clean_evidence(), draft_acceptance=0.3)
        hits = find(diagnose.diagnose(ev), "low_acceptance")
        self.assertEqual(len(hits), 1)
        summary = hits[0]["fix"]["summary"]
        self.assertIn("drafter", summary)
        self.assertIn("spec", summary)
        self.assertIn("suffix-draft", summary)
        self.assertIn("saint-tuner tune basalt", summary)

    def test_memory_cap_low(self):
        ev = dict(clean_evidence(), cap_gib=10.0, cgroup_peak_gib=10.0,
                  current_tps=211.25)
        hits = find(diagnose.diagnose(ev), "memory_cap_low")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["fix"]["detail"], {"set_gib": 14.0})

    def test_memory_cap_fine_at_recommended(self):
        ev = dict(clean_evidence(), cap_gib=13.0, cgroup_peak_gib=11.6)
        self.assertEqual(find(diagnose.diagnose(ev), "memory_cap_low"),
                         [])

    def test_kv_slower(self):
        ev = dict(clean_evidence(), kv_type="nvfp4")
        hits = find(diagnose.diagnose(ev), "kv_slower")
        self.assertEqual(len(hits), 1)
        gain = hits[0]["fix"]["estimated_gain"]
        self.assertEqual(gain["from_tps"], 268.1)
        self.assertEqual(gain["to_tps"], 288.7)
        self.assertIn("verified", gain["basis"])
        self.assertEqual(hits[0]["fix"]["kind"], "plan")
        ev = dict(clean_evidence(), kv_type="int8")
        self.assertEqual(find(diagnose.diagnose(ev), "kv_slower"), [])

    def test_low_acceptance(self):
        ev = dict(clean_evidence(), draft_acceptance=0.31)
        hits = find(diagnose.diagnose(ev), "low_acceptance")
        self.assertEqual(len(hits), 1)
        self.assertTrue(any("31%" in e for e in hits[0]["evidence"]))
        ev = dict(clean_evidence(), draft_acceptance=0.8)
        self.assertEqual(find(diagnose.diagnose(ev), "low_acceptance"),
                         [])

    def test_thinking_bloat(self):
        ev = dict(clean_evidence(), thinking_share=0.72)
        hits = find(diagnose.diagnose(ev), "thinking_bloat")
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["fix"]["changes_output"])
        ev = dict(clean_evidence(), thinking_share=0.4)
        self.assertEqual(find(diagnose.diagnose(ev), "thinking_bloat"),
                         [])

    def test_offload_limits(self):
        # 6e8 bytes per token over the measured 14.2 GB/s PCIe link caps
        # at about 23.7 tok/s, under a 20 tok/s current speed
        ev = dict(clean_evidence(), expert_bytes_per_token=6e8,
                  current_tps=20.0)
        hits = find(diagnose.diagnose(ev), "offload_limits")
        self.assertEqual(len(hits), 1)
        ev = dict(clean_evidence(), expert_bytes_per_token=1e8,
                  current_tps=100.0)
        self.assertEqual(find(diagnose.diagnose(ev), "offload_limits"),
                         [])

    def test_memory_pressure(self):
        ev = dict(clean_evidence(), psi_full_avg10=14.2,
                  swap_growth_gib=1.1, cap_gib=14.0)
        hits = find(diagnose.diagnose(ev), "memory_pressure")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["fix"]["kind"], "memory_cap")
        self.assertEqual(hits[0]["fix"]["detail"], {"set_gib": 13.0})
        ev = dict(clean_evidence())
        self.assertEqual(find(diagnose.diagnose(ev),
                              "memory_pressure"), [])

    def test_wrong_pack(self):
        ev = dict(clean_evidence(), experts_ssd_gib=2.7, cap_gib=14.0,
                  cgroup_peak_gib=11.6)
        hits = find(diagnose.diagnose(ev), "wrong_pack")
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["fix"]["changes_output"])
        self.assertIn("322.5", str(hits[0]["fix"]["estimated_gain"]))
        # an all-VRAM pack or a bigger card stays quiet
        ev = dict(clean_evidence(), pack="qwen4-35b-a3b-stq-2.75")
        self.assertEqual(find(diagnose.diagnose(ev), "wrong_pack"), [])

    def test_tmpfs_holds_ram_explains_never_deletes(self):
        ev = dict(clean_evidence(), tmpfs_held_gib=6.0)
        hits = find(diagnose.diagnose(ev), "tmpfs_holds_ram")
        self.assertEqual(len(hits), 1)
        text = " ".join(hits[0]["evidence"]) + hits[0]["fix"]["summary"]
        self.assertIn("frees on reboot", text)
        self.assertIn("never deletes", hits[0]["fix"]["summary"])
        ev = dict(clean_evidence(), tmpfs_held_gib=0.2)
        self.assertEqual(find(diagnose.diagnose(ev), "tmpfs_holds_ram"),
                         [])

    def test_bad_evidence_refused(self):
        with self.assertRaises(ValueError):
            diagnose.diagnose("not a dict")


class TestRenderText(unittest.TestCase):
    def test_plain_words_and_no_dashes(self):
        ev = dict(clean_evidence(), experts_ssd_gib=2.7, cap_gib=10.0,
                  cgroup_peak_gib=10.0, current_tps=211.25)
        text = diagnose.render_text(diagnose.diagnose(ev))
        self.assertIn("Bottleneck", text)
        self.assertIn("evidence:", text)
        self.assertIn("fix:", text)
        self.assertIn("estimated gain:", text)
        self.assertIn("saint-tuner diagnose --fix experts_on_ssd", text)
        self.assertIn("advice only", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_clean_says_nothing_to_fix(self):
        text = diagnose.render_text(diagnose.diagnose(clean_evidence()))
        self.assertIn("No bottleneck found", text)
        self.assertIn("advice only", text)


class TestApplyFix(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="p31e-diag-")
        self.ev = dict(clean_evidence(), cap_gib=10.0,
                       cgroup_peak_gib=10.0, current_tps=211.25)
        self.finding = find(diagnose.diagnose(self.ev),
                            "memory_cap_low")[0]

    def io(self, answers=("y\n",), measure=None):
        it = iter(answers)
        return diagnose.DiagnoseIo(
            state_dir=self.dir, has_tty=lambda: True,
            ask=lambda prompt: next(it, None), measure=measure)

    def args(self, **kw):
        base = dict(fix=None, json=False)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def log_events(self):
        path = memory_cap.setting_log_path(self.dir)
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    def test_decline_writes_nothing(self):
        io_ = self.io(answers=("n\n",))
        lines = []
        result = diagnose.apply_fix(self.finding, self.ev, io_, lines)
        self.assertFalse(result["applied"])
        self.assertIsNone(memory_cap.saved_setting_gib(self.dir))
        self.assertEqual(self.log_events(), [])
        self.assertTrue(any("Not applied" in l for l in lines))

    def test_no_terminal_refuses(self):
        io_ = diagnose.DiagnoseIo(state_dir=self.dir,
                                  has_tty=lambda: False)
        lines = []
        result = diagnose.apply_fix(self.finding, self.ev, io_, lines)
        self.assertFalse(result["applied"])
        self.assertIsNone(memory_cap.saved_setting_gib(self.dir))

    def test_accept_and_better_keeps_and_logs(self):
        io_ = self.io(measure=lambda cap: 288.7)
        lines = []
        result = diagnose.apply_fix(self.finding, self.ev, io_, lines)
        self.assertTrue(result["applied"])
        self.assertTrue(result["kept"])
        self.assertFalse(result["reverted"])
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 14.0)
        events = self.log_events()
        self.assertEqual([e["event"] for e in events],
                         ["memory-cap-diagnose-fix"])
        self.assertIsNone(events[0]["old_cap_gib"])
        self.assertEqual(events[0]["new_cap_gib"], 14.0)
        self.assertTrue(any("kept" in l for l in lines))

    def test_accept_and_worse_reverts_and_logs_both(self):
        io_ = self.io(measure=lambda cap: 150.0)
        lines = []
        result = diagnose.apply_fix(self.finding, self.ev, io_, lines)
        self.assertTrue(result["applied"])
        self.assertFalse(result["kept"])
        self.assertTrue(result["reverted"])
        # the revert restores the recommended size (nothing was saved
        # before) and both directions are logged
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 13.0)
        events = self.log_events()
        self.assertEqual([e["event"] for e in events],
                         ["memory-cap-diagnose-fix",
                          "memory-cap-diagnose-revert"])
        self.assertEqual(events[1]["old_cap_gib"], 14.0)
        self.assertEqual(events[1]["new_cap_gib"], 13.0)
        self.assertTrue(any("reverted by itself" in l for l in lines))

    def test_plan_only_fix_is_never_applied(self):
        ev = dict(clean_evidence(), kv_type="nvfp4")
        finding = find(diagnose.diagnose(ev), "kv_slower")[0]
        io_ = self.io()
        lines = []
        result = diagnose.apply_fix(finding, ev, io_, lines)
        self.assertFalse(result["applied"])
        self.assertEqual(result["reason"], "plan-only fix")
        self.assertIsNone(memory_cap.saved_setting_gib(self.dir))

    def test_cmd_fix_unknown_id_refused(self):
        out, err = io.StringIO(), io.StringIO()
        rc = diagnose.cmd_diagnose(self.args(fix="no-such-id"),
                                   out=out, err=err, io=self.io(),
                                   evidence_fn=lambda: clean_evidence())
        self.assertEqual(rc, 2)
        self.assertIn("no current finding", err.getvalue())

    def test_cmd_advice_only_by_default(self):
        out, err = io.StringIO(), io.StringIO()
        rc = diagnose.cmd_diagnose(self.args(), out=out, err=err,
                                   io=self.io(),
                                   evidence_fn=lambda: self.ev)
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("Bottleneck", text)
        self.assertIn("advice only", text)
        self.assertIsNone(memory_cap.saved_setting_gib(self.dir))

    def test_cmd_json(self):
        out = io.StringIO()
        rc = diagnose.cmd_diagnose(self.args(json=True), out=out,
                                   err=io.StringIO(), io=self.io(),
                                   evidence_fn=lambda: self.ev)
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        ids = [f["id"] for f in data["findings"]]
        self.assertIn("memory_cap_low", ids)

    def test_cmd_fix_accept_through_the_command(self):
        io_ = self.io(measure=lambda cap: 290.0)
        out = io.StringIO()
        rc = diagnose.cmd_diagnose(self.args(fix="memory_cap_low"),
                                   out=out, err=io.StringIO(), io=io_,
                                   evidence_fn=lambda: self.ev)
        self.assertEqual(rc, 0)
        self.assertEqual(memory_cap.saved_setting_gib(self.dir), 14.0)


class TestLay(unittest.TestCase):
    def test_diagnose_lay_complete(self):
        from saint_observer import hints
        lay = hints.lay("hint:diagnose")
        self.assertIsNotNone(lay)
        for field in ("what", "pros", "cons", "who"):
            self.assertGreater(len(lay[field]), 24)
        self.assertEqual(hints.lay_problems(), [])


if __name__ == "__main__":
    unittest.main()
