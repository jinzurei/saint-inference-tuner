"""CLI tests for the caller-supplied, read-only speculation headroom check."""
import contextlib
import io
import os
import sys
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_tmproot  # noqa: F401,E402
from saint_observer import cli, oslayer  # noqa: E402


UNKNOWN_PHRASE = (
    "Saint could not confirm support on this machine, so it will not recommend this.")


def invoke(argv, sensor):
    stdout = io.StringIO()
    stderr = io.StringIO()
    with mock.patch.object(oslayer, "detect", return_value=sensor):
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = cli.main(argv)
            except SystemExit as exc:
                code = exc.code
    return code, stdout.getvalue(), stderr.getvalue()


def sensor(name):
    return {"os": name, "features": {}}


class TestHeadroomCli:
    def test_complete_values_reuse_check_and_report_no_speedup(self):
        code, out, err = invoke(
            ["headroom", "--free-vram", "2000", "--draft-weights", "100",
             "--draft-kv", "200", "--verify-buffer", "100",
             "--safety-margin", "100"], sensor("linux"))
        assert code == 0, err
        assert "Decision: offered" in out
        assert "Total needed: 500 bytes" in out
        assert "Surplus: 1500 bytes" in out
        assert "no speedup was measured" in out
        assert "Linux: caller-supplied byte arithmetic only" in out
        assert all(system in out for system in ("Windows:", "macOS:"))

    def test_memory_pressure_prevents_offer(self):
        code, out, err = invoke(
            ["headroom", "--free-vram", "2000", "--draft-weights", "100",
             "--draft-kv", "200", "--verify-buffer", "100",
             "--page-cache-churn"], sensor("windows"))
        assert code == 0, err
        assert "Decision: not offered" in out
        assert "page cache is churning" in out
        assert "Windows: the same arithmetic" in out

    def test_direct_io_flag_prevents_offer(self):
        code, out, err = invoke(
            ["headroom", "--free-vram", "2000", "--draft-weights", "100",
             "--draft-kv", "200", "--verify-buffer", "100", "--direct-io"],
            sensor("linux"))
        assert code == 0, err
        assert "Decision: not offered" in out
        assert "direct I/O is active" in out

    def test_missing_numbers_do_not_invent_and_include_unknown_os_notice(self):
        code, out, err = invoke(["headroom"], sensor("unknown"))
        assert code == 2
        assert out == ""
        assert "--free-vram, --draft-weights, --draft-kv, and --verify-buffer" in err
        assert "does not measure the GPU or invent measurements" in err
        assert err.count(UNKNOWN_PHRASE) == 1
        assert all(system in err for system in ("Linux:", "Windows:", "macOS:"))

    def test_unknown_os_with_surplus_does_not_recommend_speculation(self):
        code, out, err = invoke(
            ["headroom", "--free-vram", "2000", "--draft-weights", "100",
             "--draft-kv", "200", "--verify-buffer", "100"],
            sensor("unknown"))
        assert code == 0, err
        assert "Decision: not offered" in out
        assert "OS support could not be confirmed" in out
        assert UNKNOWN_PHRASE in out

    def test_invalid_values_print_os_notes_and_exit_two(self):
        code, out, err = invoke(
            ["headroom", "--free-vram", "-1", "--draft-weights", "100",
             "--draft-kv", "200", "--verify-buffer", "100"],
            sensor("macos"))
        assert code == 2
        assert out == ""
        assert "free_vram_bytes must be >= 0" in err
        assert "macOS: the same arithmetic" in err
        assert "Saint detected macOS" in err

    def test_argparse_usage_error_prints_per_feature_os_notes(self):
        code, out, err = invoke(["headroom", "--free-vram", "not-a-number"],
                                sensor("windows"))
        assert code == 2
        assert out == ""
        assert "Windows: the same arithmetic" in err
        assert "Linux:" in err and "macOS:" in err
