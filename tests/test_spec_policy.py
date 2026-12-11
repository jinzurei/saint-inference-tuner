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


if __name__ == "__main__":
    unittest.main()
