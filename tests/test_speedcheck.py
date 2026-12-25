import random
import unittest

from saint_observer import speedcheck as s


def arm(base, noise, rng):
    def f():
        return {"prompt_tps": base * 10 * (1 + rng.gauss(0, noise)), "decode_tps": base * (1 + rng.gauss(0, noise))}
    return f


class SpeedCheck(unittest.TestCase):
    def test_detects_clear_win(self):
        rng = random.Random(1)
        r = s.run_ab(arm(30, 0.02, rng), arm(36, 0.02, rng), max_pairs=30)
        self.assertEqual(r["verdict"], "B faster")
        self.assertGreater(r["intervals"]["decode_tps"]["lower"], 0)

    def test_detects_loss(self):
        rng = random.Random(2)
        r = s.run_ab(arm(36, 0.02, rng), arm(30, 0.02, rng), max_pairs=30)
        self.assertEqual(r["verdict"], "A faster")

    def test_detects_five_percent_win_with_low_noise(self):
        rng = random.Random(5)
        r = s.run_ab(arm(30, 0.01, rng), arm(31.5, 0.01, rng), max_pairs=40)
        self.assertEqual(r["verdict"], "B faster")

    def test_no_win_keeps_current(self):
        rng = random.Random(3)
        r = s.run_ab(arm(30, 0.05, rng), arm(30, 0.05, rng), max_pairs=8)
        self.assertIn(r["verdict"], ("no clear win, keep current", "no meaningful difference"))

    def test_alternating_order_and_warmup(self):
        calls = []
        r = s.run_ab(lambda: calls.append("A") or {"decode_tps": 1, "prompt_tps": 1},
                     lambda: calls.append("B") or {"decode_tps": 1, "prompt_tps": 1}, max_pairs=4, warmup=1)
        self.assertEqual(calls[:2], ["A", "B"])
        self.assertEqual([p["order"] for p in r["pairs"]], ["AB", "BA", "AB", "BA"])

    def test_anytime_validity_false_positive_rate(self):
        # Under no true difference, peeking after every pair must stay at or under alpha.
        fp = 0
        trials = 200
        for k in range(trials):
            rng = random.Random(1000 + k)
            cs = s.ConfidenceSequence(alpha=0.05)
            for _ in range(60):
                lo, hi = cs.update(rng.gauss(0, 0.1))
                if lo > 0 or hi < 0:
                    fp += 1
                    break
        self.assertLessEqual(fp / trials, 0.05)

    def test_prompt_and_decode_reported_separately(self):
        rng = random.Random(4)
        r = s.run_ab(arm(30, 0.01, rng), arm(33, 0.01, rng), max_pairs=10)
        self.assertIn("prompt_tps", r["intervals"])
        self.assertIn("decode_tps", r["intervals"])


if __name__ == "__main__":
    unittest.main()
