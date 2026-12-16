import io
from contextlib import redirect_stdout
from unittest import mock

from saint_observer import cli, cli_ui, idle_hardware, npu_check, oslayer


LINUX = {"os": "linux", "features": {"npu_check": True}}
DEVICE = {"name": "accel0", "driver": "amdxdna"}
UNKNOWN_PHRASE = (
    "Saint could not confirm support on this machine, so it will not recommend this."
)


def test_detected_npu_is_named_without_running_an_engine():
    report = npu_check.build_report(LINUX, [DEVICE])
    text = npu_check.render_text(report)

    assert report["status"] == "detected"
    assert "NPU detected: accel0 (driver amdxdna)." in text
    assert "could in principle run a small drafter" in text
    assert "Saint has no NPU engine adapter and did not run one." in text
    assert "no GPU or NPU touched" in text
    assert "no speedup claim" in text
    assert report["started_nothing"] and report["changed_nothing"]


def test_empty_accelerator_list_reports_no_npu_detected():
    report = npu_check.build_report(LINUX, [])
    assert report["status"] == "not_detected"
    assert "No NPU was detected." in npu_check.render_text(report)


def test_missing_accelerator_support_uses_exact_unknown_phrase():
    report = npu_check.build_report({"os": "linux", "features": {"npu_check": True}}, None)
    assert report["status"] == "unknown"
    assert UNKNOWN_PHRASE in report["lines"]


def test_os_notes_explain_all_platforms_and_unknown_support():
    for platform, machine, detected in (
            ("Linux", "x86_64", "Saint detected Linux."),
            ("Windows", "AMD64", "Saint detected Windows."),
            ("Darwin", "arm64", "Saint detected macOS"),
            ("Plan9", "x86_64", UNKNOWN_PHRASE)):
        sensor = oslayer.detect(platform_system=platform, machine=machine,
                                env={}, which=lambda _name: None,
                                read_text=lambda _path: None)
        report = npu_check.build_report(sensor, None)
        text = npu_check.render_text(report)
        assert detected in text
        assert "Linux:" in text and "Windows:" in text and "macOS:" in text
        if platform != "Linux":
            assert UNKNOWN_PHRASE in text


def test_report_uses_injected_accelerator_detector():
    with mock.patch.object(idle_hardware, "read_accel", return_value=[DEVICE]) as read:
        report = npu_check.report(sensor=LINUX, sys_root="/injected/sys")
    read.assert_called_once_with(sys_root="/injected/sys")
    assert report["status"] == "detected"


def test_command_dispatch_prints_read_only_report():
    fake = npu_check.build_report(LINUX, [DEVICE])
    with mock.patch.object(npu_check, "report", return_value=fake):
        output = io.StringIO()
        with redirect_stdout(output):
            assert cli.main(["npu-check"]) == 0
    assert "NPU detected: accel0" in output.getvalue()


def test_expert_handler_uses_injected_sensor_and_accelerator(monkeypatch):
    sensor = oslayer.detect(platform_system="Linux", machine="x86_64",
                            env={}, which=lambda _name: None,
                            read_text=lambda _path: None)
    deps = cli_ui.CliUiDeps(os_sensor=sensor)
    ui = cli_ui.CliUi(stdin=io.StringIO(), stdout=io.StringIO(),
                      stderr=io.StringIO(), deps=deps, is_tty=lambda: True)
    with monkeypatch.context() as patch:
        patch.setattr(npu_check, "report",
                      lambda sensor=None: npu_check.build_report(sensor, [DEVICE]))
        ui.show_npu_check()
    assert "NPU detected: accel0" in ui.out.getvalue()


def test_expert_output_explains_each_os_without_hardware_probes(monkeypatch):
    for platform, machine, detected in (
            ("Linux", "x86_64", "Saint detected Linux."),
            ("Windows", "AMD64", "Saint detected Windows."),
            ("Darwin", "arm64", "Saint detected macOS")):
        sensor = oslayer.detect(platform_system=platform, machine=machine,
                                env={}, which=lambda _name: None,
                                read_text=lambda _path: None)
        deps = cli_ui.CliUiDeps(os_sensor=sensor)
        ui = cli_ui.CliUi(stdin=io.StringIO(), stdout=io.StringIO(),
                          stderr=io.StringIO(), deps=deps, is_tty=lambda: True)
        with monkeypatch.context() as patch:
            patch.setattr(npu_check, "report",
                          lambda sensor=None: npu_check.build_report(sensor, []))
            ui.show_npu_check()
        text = ui.out.getvalue()
        assert detected in text
        assert "Linux:" in text and "Windows:" in text and "macOS:" in text
        if platform != "Linux":
            assert UNKNOWN_PHRASE in text


def test_os_detection_disables_gpu_discovery(monkeypatch):
    observed = {}

    def fake_detect(**kwargs):
        observed.update(kwargs)
        return {"os": "linux", "features": {}}

    monkeypatch.setattr(npu_check.oslayer, "detect", fake_detect)
    npu_check.detect_os()
    assert observed["which"]("nvidia-smi") is None
    assert observed["run"](["nvidia-smi"]) is None
