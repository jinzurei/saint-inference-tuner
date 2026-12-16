"""Read-only integrated GPU check tests with injected probe results."""
import io
from contextlib import redirect_stdout
from unittest import mock

from saint_observer import cli, cli_ui, igpu_check, oslayer


UNKNOWN_PHRASE = (
    "Saint could not confirm support on this machine, so it will not recommend this."
)
LINUX = {"os": "linux", "features": {"idle_hardware_probe": True}}
DISCRETE = {"kind": "discrete", "name": "Main GPU", "card": "card1"}
INTEGRATED = {"kind": "integrated", "name": "Integrated GPU", "card": "card0"}


def test_detected_idle_igpu_is_named_without_running_a_drafter():
    result = igpu_check.build_report(
        {"platform": "linux", "gpus": [DISCRETE, INTEGRATED]}, LINUX)
    text = igpu_check.render_text(result)

    assert result["status"] == "detected"
    assert "Integrated GPU (card0)" in text
    assert "could in principle host a small drafter" in text
    assert "this check did not run a drafter on it" in text
    assert "No engine was started" in text
    assert "no GPU was touched" in text
    assert "No speedup is claimed" in text
    assert result["started_nothing"] and result["changed_nothing"]


def test_no_idle_igpu_is_reported_plainly():
    result = igpu_check.build_report(
        {"platform": "linux", "gpus": [DISCRETE]}, LINUX)
    assert result["status"] == "not_detected"
    assert "No idle integrated GPU was detected." in result["lines"]
    assert UNKNOWN_PHRASE not in result["lines"]


def test_report_uses_injected_idle_hardware_probe():
    calls = []

    def probe():
        calls.append(True)
        return {"platform": "linux", "gpus": [DISCRETE, INTEGRATED]}

    result = igpu_check.report(sensor=LINUX, probe_fn=probe)
    assert calls == [True]
    assert result["status"] == "detected"


def test_unsupported_and_unknown_os_do_not_probe_and_explain_all_platforms():
    for platform, machine, expected in (
            ("Windows", "AMD64", "Saint detected Windows."),
            ("Darwin", "arm64", "Saint detected macOS"),
            ("Plan9", "x86_64", UNKNOWN_PHRASE)):
        sensor = oslayer.detect(platform_system=platform, machine=machine,
                                env={}, which=lambda _name: None,
                                run=lambda _argv: None, read_text=lambda _path: None)
        probe = mock.Mock(side_effect=AssertionError("unsupported OS must not probe"))
        result = igpu_check.report(sensor=sensor, probe_fn=probe)
        text = igpu_check.render_text(result)
        assert result["status"] == "unknown"
        assert expected in text
        assert text.splitlines().count(UNKNOWN_PHRASE) == 1
        assert "Linux:" in text and "Windows:" in text and "macOS:" in text
        probe.assert_not_called()


def test_linux_probe_failure_prints_exact_support_phrase():
    result = igpu_check.report(sensor=LINUX, probe_fn=lambda: None)
    assert result["status"] == "unknown"
    assert UNKNOWN_PHRASE in result["lines"]


def test_cli_and_expert_handler_render_the_read_only_check():
    expected = igpu_check.build_report(
        {"platform": "linux", "gpus": [DISCRETE, INTEGRATED]}, LINUX)
    output = io.StringIO()
    with mock.patch.object(igpu_check, "report", return_value=expected), \
            redirect_stdout(output):
        assert cli.main(["igpu-check"]) == 0
    assert "Integrated GPU (card0)" in output.getvalue()

    ui_output = io.StringIO()
    ui = cli_ui.CliUi(stdin=io.StringIO(), stdout=ui_output,
                      stderr=io.StringIO(),
                      deps=cli_ui.CliUiDeps(os_sensor=LINUX))
    with mock.patch.object(igpu_check, "report", return_value=expected):
        ui.show_igpu_check()
    assert "Integrated GPU (card0)" in ui_output.getvalue()
