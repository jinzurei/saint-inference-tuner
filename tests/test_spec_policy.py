"""Tests for saint_observer.spec_policy (steps 23 and 24). Pure arithmetic; nothing written or deleted."""
import unittest

from saint_observer import spec_policy as sp


class KChoice(unittest.TestCase):
    def test_expected_tokens(self):
        p = sp.KPolicy(k_set=(0, 1, 2), prior_accept=0.5)
        self.assertEqual(p.expected_tokens(0), 1.0)
        self.assertAlmostEqual(p.expected_tokens(2), 1 + 0.5 + 0.25)

    def test_calibration_steps_are_plain(self):
        p = sp.KPolicy(calib_steps=3)
        self.assertEqual([p.choose() for _ in range(1)], [0])
        for _ in range(3):
            p.observe(0, 0, 0.03)
        self.assertNotEqual(p.choose(), 0)

    def test_high_acceptance_cheap_verify_picks_long(self):
        p = sp.KPolicy(calib_steps=0, explore_every=0, prior_accept=0.95)
        for k in p.k_set:
            p.t[k] = 0.030 + 0.001 * k          # verify nearly free per extra token
        self.assertEqual(p.best(), 7)

    def test_moe_expensive_verify_turns_off(self):
        # MoE: every extra drafted token pulls more experts, so T(K) grows fast; low acceptance -> K = 0.
        p = sp.KPolicy(calib_steps=0, explore_every=0, prior_accept=0.3)
        for k in p.k_set:
            p.t[k] = 0.030 * (1 + 0.6 * k)
        self.assertEqual(p.best(), 0)

    def test_observe_updates_acceptance_and_cost(self):
        p = sp.KPolicy(k_set=(0, 1, 2, 3), prior_accept=0.5, ema=0.5)
        p.observe(3, 1, 0.05)
        self.assertAlmostEqual(p.acc[0], 0.75)
        self.assertAlmostEqual(p.acc[1], 0.25)
        self.assertAlmostEqual(p.acc[2], 0.5)
        self.assertEqual(p.t[3], 0.05)
        with self.assertRaises(ValueError):
            p.observe(2, 3, 0.1)

    def test_interpolation(self):
        p = sp.KPolicy(k_set=(0, 1, 2, 3, 4))
        p.t = {0: 0.02, 4: 0.06}
        self.assertAlmostEqual(p.step_time(2), 0.04)
        self.assertEqual(sp.KPolicy().step_time(3), 1 + 0.15 * 3)

    def test_explore_is_one_step_longer(self):
        p = sp.KPolicy(calib_steps=0, explore_every=1, prior_accept=0.3)
        for k in p.k_set:
            p.t[k] = 0.030 * (1 + 0.6 * k)
        self.assertEqual(p.choose(), 1)

    def test_k_set_needs_zero(self):
        with self.assertRaises(ValueError):
            sp.KPolicy(k_set=(1, 2))

    def test_policy_parameter_bounds(self):
        for kwargs in (
            {"prior_accept": 1.5},
            {"prior_accept": -0.1},
            {"prior_accept": float("nan")},
            {"ema": 0.0},
            {"ema": 1.5},
            {"ema": float("inf")},
            {"prior_cost_per_k": -0.01},
            {"calib_steps": -1},
            {"explore_every": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                sp.KPolicy(**kwargs)
        with self.assertRaises(ValueError):
            sp.KPolicy().observe(1, 0, float("nan"))

    def test_k_beyond_k_max_rejected(self):
        with self.assertRaises(ValueError):
            sp.KPolicy(k_set=(0, 1, 2)).observe(3, 0, 0.03)


class Switch(unittest.TestCase):
    def test_turns_off_after_n_bad_windows_and_backs_off(self):
        s = sp.SessionSwitch(window=2, n_bad=2, backoff0=4)
        for _ in range(4):                       # 2 windows of utility 0.8
            s.observe(tokens=1.2, k=2, t_k=1.5, t_0=1.0)
        self.assertFalse(s.drafting())
        for _ in range(4):
            s.observe(1, 0, 1.0, 1.0)
        self.assertTrue(s.drafting())            # probing
        for _ in range(2):                       # probe fails
            s.observe(1.2, 2, 1.5, 1.0)
        self.assertFalse(s.drafting())
        self.assertEqual(s.backoff, 8)
        self.assertEqual(s.events, ["off", "probe", "off"])

    def test_probe_needs_hysteresis_margin(self):
        s = sp.SessionSwitch(window=1, n_bad=1, backoff0=1, hysteresis=0.05)
        s.observe(0.9, 1, 1.0, 1.0)              # U = 0.9 -> off
        s.observe(1, 0, 1, 1)                    # back-off over -> probe
        s.observe(1.02, 1, 1.0, 1.0)             # U = 1.02 < 1.05 -> stays off
        self.assertFalse(s.drafting())
        s2 = sp.SessionSwitch(window=1, n_bad=1, backoff0=1)
        s2.observe(0.9, 1, 1.0, 1.0); s2.observe(1, 0, 1, 1); s2.observe(1.5, 1, 1.0, 1.0)
        self.assertTrue(s2.drafting())
        self.assertEqual(s2.backoff, 1)

    def test_good_windows_reset_bad_count(self):
        s = sp.SessionSwitch(window=1, n_bad=2)
        s.observe(0.5, 1, 1.0, 1.0)
        s.observe(2.0, 1, 1.0, 1.0)
        s.observe(0.5, 1, 1.0, 1.0)
        self.assertTrue(s.drafting())

    def test_switch_bounds_and_observation_validation(self):
        for kwargs in (
            {"window": 0},
            {"n_bad": 0},
            {"hysteresis": -0.05},
            {"hysteresis": float("nan")},
            {"backoff0": 8, "backoff_max": 4},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                sp.SessionSwitch(**kwargs)
        with self.assertRaises(ValueError):
            sp.SessionSwitch().observe(-1.0, 1, 1.0, 1.0)

    def test_last_utility_recorded_per_completed_window(self):
        s = sp.SessionSwitch(window=2, n_bad=2, backoff0=4)
        self.assertIsNone(s.last_u)
        s.observe(1.2, 2, 1.5, 1.0)
        self.assertIsNone(s.last_u)
        s.observe(1.2, 2, 1.5, 1.0)
        self.assertAlmostEqual(s.last_u, 0.8)

    def test_k0_windows_fire_when_policy_shows_drafting_loses(self):
        # The live 1515 finding: the policy abandons a losing K after one step, so pure K=0
        # windows (utility exactly 1.0) reset the counter forever. switch_t_k scores a K=0 step
        # against the policy's best drafting alternative, so parked-K=0 windows count as losing.
        p = sp.KPolicy(k_set=(0, 7), calib_steps=8)
        s = sp.SessionSwitch(window=16, n_bad=3)
        for _ in range(8):
            p.observe(0, 0, 0.02)                # calibration: T(0) measured
        p.observe(7, 1, 0.5)                     # one real losing K=7 step (~25x T(0))
        self.assertEqual(p.best(), 0)
        self.assertEqual(p.probe_k(), 7)
        self.assertGreater(p.best_draft_utility(), 0.0)
        self.assertLess(p.best_draft_utility(), 1.0)
        for _ in range(3 * 16):
            s.observe(1.0, 0, p.switch_t_k(0), p.step_time(0))
        self.assertFalse(s.drafting())
        self.assertEqual(s.events, ["off"])

    def test_k0_windows_without_losing_evidence_never_fire(self):
        p = sp.KPolicy()
        self.assertEqual(p.best_draft_utility(), -1.0)
        self.assertEqual(p.switch_t_k(0), p.step_time(0))
        for _ in range(8):
            p.observe(0, 0, 0.02)                # only K=0 measured: prior says drafting wins
        self.assertGreater(p.best_draft_utility(), 1.0)
        s = sp.SessionSwitch(window=1, n_bad=1, backoff0=1)
        for _ in range(64):
            s.observe(1.0, 0, p.switch_t_k(0), p.step_time(0))
        self.assertTrue(s.drafting())
        self.assertEqual(s.events, [])

    def test_probe_drafts_best_positive_k_and_winning_probe_turns_on(self):
        p = sp.KPolicy(calib_steps=0, explore_every=0)
        p.t[0] = 0.02
        p.t[7] = 0.5
        self.assertGreater(p.probe_k(), 0)
        s = sp.SessionSwitch(window=1, n_bad=1, backoff0=2, backoff_max=8)
        s.observe(1.0, 0, p.switch_t_k(0), p.step_time(0))      # losing K=0 window -> off
        self.assertFalse(s.drafting())
        s.observe(1.0, 0, p.switch_t_k(0), p.step_time(0))
        s.observe(1.0, 0, p.switch_t_k(0), p.step_time(0))      # backoff over -> probe
        self.assertTrue(s.probing)
        p.t[2] = 0.021                            # fresh probe measurement: drafting wins now
        self.assertEqual(p.probe_k(), 2)
        s.observe(2.0, p.probe_k(), p.switch_t_k(2), p.step_time(0))
        self.assertTrue(s.drafting())
        self.assertFalse(s.probing)
        self.assertEqual(s.events, ["off", "probe", "on"])

    def test_full_hysteresis_backoff_cycle(self):
        # off -> probe on -> off -> failed probe (backoff doubles) -> off -> probe on
        s = sp.SessionSwitch(window=2, n_bad=2, hysteresis=0.05, backoff0=2,
                             backoff_max=8)
        for _ in range(4):
            s.observe(1.2, 3, 1.5, 1.0)
        self.assertFalse(s.drafting())
        self.assertAlmostEqual(s.last_u, 0.8)
        for _ in range(2):
            s.observe(1, 0, 1.0, 1.0)
        self.assertTrue(s.drafting())
        self.assertTrue(s.probing)
        for _ in range(2):
            s.observe(1.1, 2, 1.0, 1.0)
        self.assertTrue(s.drafting())
        self.assertFalse(s.probing)          # probe passed the hysteresis margin
        for _ in range(4):
            s.observe(1.2, 3, 1.5, 1.0)
        self.assertFalse(s.drafting())
        for _ in range(2):
            s.observe(1, 0, 1.0, 1.0)
        self.assertTrue(s.probing)
        for _ in range(2):
            s.observe(1.0, 1, 1.0, 1.0)
        self.assertFalse(s.drafting())
        self.assertEqual(s.backoff, 4)       # failed probe doubles the backoff
        for _ in range(4):
            s.observe(1, 0, 1.0, 1.0)
        self.assertTrue(s.probing)
        for _ in range(2):
            s.observe(2.0, 3, 1.0, 1.0)
        self.assertTrue(s.drafting())
        self.assertFalse(s.probing)
        self.assertEqual(s.backoff, 2)
        self.assertAlmostEqual(s.last_u, 2.0)
        self.assertEqual(s.events,
                         ["off", "probe", "on", "off", "probe", "off", "probe", "on"])


class StepAccount(unittest.TestCase):
    def test_single_pass_step(self):
        a = sp.SpecStepAccount()
        a.begin(3)
        self.assertFalse(a.record_verify(3, 2, False))
        a.finish_tokens(3)
        self.assertEqual((a.drafted, a.accepted, a.tokens), (3, 2, 3))
        self.assertFalse(a.pending)
        self.assertFalse(a.replay)

    def test_checkpoint_replay_step_feeds_early_stop_once(self):
        # Standard transformer (use_ckpt_tgt): partial acceptance restores the
        # checkpoint and replays accepted tokens; the logical step must still
        # record the original draft/accept counts and turn off low-utility drafting.
        a = sp.SpecStepAccount()
        a.begin(3)
        self.assertTrue(a.record_verify(3, 0, True))
        self.assertFalse(a.record_verify(1, 1, False))
        a.finish_tokens(1)
        s = sp.SessionSwitch(window=1, n_bad=1, backoff0=4)
        s.observe(float(a.tokens), a.k, 1.5, 1.0)
        self.assertFalse(s.drafting())
        self.assertEqual((a.drafted, a.accepted, a.tokens), (3, 0, 1))

    def test_finish_before_complete_rejected(self):
        a = sp.SpecStepAccount()
        a.begin(2)
        with self.assertRaises(ValueError):
            a.finish_tokens(1)


if __name__ == "__main__":
    unittest.main()
