import os
import unittest
from unittest import mock

from saint_observer.engines import buckwell


def _sensor(os_name, basalt):
    return {"os": os_name, "features": {"basalt": basalt}}


class TestBuckwellAdapter(unittest.TestCase):
    def test_requires_a_configured_binary_path(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "SAINT_BUCKWELL_BIN"):
                buckwell.launch_command(
                    model_path="/models/stock-pack.basalt",
                    tokens=[1, 2, 3],
                )

    def test_command_is_only_returned_as_an_approved_opt_in_plan(self):
        with mock.patch.dict(os.environ, {"SAINT_BUCKWELL_BIN": "/opt/buckwell"}):
            with mock.patch("saint_observer.engines.buckwell.os.path.isfile",
                            return_value=True), \
                    mock.patch("saint_observer.engines.buckwell.os.access",
                               return_value=True):
                plan = buckwell.launch_plan(
                    _sensor("linux", True),
                    model_path="/models/stock-pack.basalt",
                    tokens=[7, 42, 314],
                )
        self.assertEqual(
            plan["argv"],
            ["/opt/buckwell", "--model", "/models/stock-pack.basalt",
             "--tokens", "7,42,314"],
        )
        self.assertNotIn("generate", plan["argv"])
        self.assertEqual(plan["label"], "changes output")
        self.assertTrue(plan["opt_in"])
        self.assertTrue(plan["advice_only"])
        self.assertIn("explicit y/N approval each time", plan["approval"])
        self.assertIn("Saint never starts it", plan["approval"])

    def test_requires_a_model_path_to_plan_the_accepted_basalt_command(self):
        with mock.patch.dict(os.environ, {"SAINT_BUCKWELL_BIN": "/opt/buckwell"}):
            with mock.patch("saint_observer.engines.buckwell.os.path.isfile",
                            return_value=True), \
                    mock.patch("saint_observer.engines.buckwell.os.access",
                               return_value=True):
                with self.assertRaisesRegex(RuntimeError, "model path"):
                    buckwell.launch_command(tokens=[1, 2, 3])

    def test_requires_explicit_non_empty_non_negative_integer_tokens(self):
        with mock.patch.dict(os.environ, {"SAINT_BUCKWELL_BIN": "/opt/buckwell"}):
            with mock.patch("saint_observer.engines.buckwell.os.path.isfile",
                            return_value=True), \
                    mock.patch("saint_observer.engines.buckwell.os.access",
                               return_value=True):
                cases = (
                    (mock.sentinel.missing, "explicit token IDs"),
                    ([], "non-empty sequence"),
                    ([-1], "non-negative integers"),
                    ([1, "2"], "non-negative integers"),
                    ([True], "non-negative integers"),
                )
                for tokens, message in cases:
                    with self.subTest(tokens=tokens):
                        with self.assertRaisesRegex(RuntimeError, message):
                            plan_args = {
                                "model_path": "/models/stock-pack.basalt",
                            }
                            if tokens is not mock.sentinel.missing:
                                plan_args["tokens"] = tokens
                            buckwell.launch_plan(
                                _sensor("linux", True),
                                **plan_args,
                            )

    def test_refuses_a_configured_path_without_a_binary_file(self):
        with mock.patch.dict(os.environ,
                             {"SAINT_BUCKWELL_BIN": "/missing/buckwell"}):
            with mock.patch("saint_observer.engines.buckwell.os.path.isfile",
                            return_value=False):
                with self.assertRaisesRegex(RuntimeError, "does not exist"):
                    buckwell.launch_command(
                        model_path="/models/stock-pack.basalt",
                        tokens=[1, 2, 3],
                    )

    def test_mac_and_unknown_os_do_not_offer_buckwell(self):
        from saint_observer import oslayer
        for sensor, expected in (
                (_sensor("macos", False), "macOS: Basalt runs on NVIDIA Blackwell GPUs on Linux and Windows"),
                (_sensor("unknown", "unknown"), oslayer.UNKNOWN_PHRASE)):
            with self.subTest(os=sensor["os"]):
                available, reason = buckwell.availability(sensor)
                self.assertFalse(available)
                self.assertIn(expected, reason)
                with mock.patch.dict(os.environ,
                                     {"SAINT_BUCKWELL_BIN": "/opt/buckwell"}):
                    with self.assertRaisesRegex(RuntimeError, expected):
                        buckwell.launch_plan(
                            sensor,
                            model_path="/models/stock-pack.basalt",
                            tokens=[1, 2, 3],
                        )

    def test_unknown_os_is_not_treated_as_approved(self):
        from saint_observer import oslayer
        available, reason = buckwell.availability(None)
        self.assertFalse(available)
        self.assertIn(oslayer.UNKNOWN_PHRASE, reason)


if __name__ == "__main__":
    unittest.main()
