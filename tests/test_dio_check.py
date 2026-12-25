import random
import unittest

from saint_observer import dio_check


def arm(dec, pp, rng, noise=0.01):
    return lambda: {"decode_tps": dec * (1 + rng.gauss(0, noise)), "prompt_tps": pp * (1 + rng.gauss(0, noise))}


class DioCheck(unittest.TestCase):
    def test_keep_on_clear_decode_win(self):
        rng = random.Random(1)
        r = dio_check.keep_or_revert(arm(5, 100, rng), arm(12, 100, rng), True)
        self.assertEqual(r["decision"], "keep")
        self.assertIn("decode", r["summary"])
        self.assertIn("prompt", r["summary"])

    def test_revert_when_output_changed(self):
        rng = random.Random(2)
        self.assertEqual(dio_check.keep_or_revert(arm(5, 100, rng), arm(12, 100, rng), False)["decision"], "revert")

    def test_revert_without_win(self):
        rng = random.Random(3)
        self.assertEqual(dio_check.keep_or_revert(arm(10, 100, rng, 0.05), arm(10, 100, rng, 0.05), True,
                                                  max_pairs=6)["decision"], "revert")

    def test_ask_when_prompt_clearly_worse(self):
        rng = random.Random(4)
        r = dio_check.keep_or_revert(arm(5, 200, rng), arm(12, 100, rng), True)
        self.assertEqual(r["decision"], "ask")


if __name__ == "__main__":
    unittest.main()
