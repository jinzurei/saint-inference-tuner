import json
from unittest import mock

from saint_observer import gguf_audit, osport


UNKNOWN_PHRASE = (
    "Saint could not confirm support on this machine, so it will not recommend this."
)


def _audit_for_platform(platform):
    with mock.patch.object(osport, "platform_name", return_value=platform):
        return gguf_audit.audit("unavailable-test-model.gguf", hash_file=False)


def test_linux_os_notes():
    result = _audit_for_platform("linux")

    assert result["os"] == "linux"
    assert "Saint detected Linux." in result["notes"][0]
    assert "Linux uses the supplied path" in result["notes"][1]
    assert "Windows uses drive-letter paths and ACL permissions" in result["notes"][1]
    assert "macOS uses POSIX paths and permissions" in result["notes"][1]
    assert "permissions deny access" in result["notes"][2]


def test_windows_os_notes():
    result = _audit_for_platform("windows")

    assert result["os"] == "windows"
    assert "Saint detected Windows." in result["notes"][0]
    assert "Windows uses drive-letter paths and ACL permissions" in result["notes"][1]


def test_macos_os_notes():
    result = _audit_for_platform("macos")

    assert result["os"] == "macos"
    assert "Saint detected macOS." in result["notes"][0]
    assert "macOS uses POSIX paths and permissions" in result["notes"][1]
    assert "privacy controls may also block access" in result["notes"][1]


def test_unknown_os_notes_do_not_recommend_support():
    result = _audit_for_platform("unknown")
    notes = " ".join(result["notes"])

    assert result["os"] == "unknown"
    assert result["notes"][0] == "OS detected: unknown. " + UNKNOWN_PHRASE
    assert notes.count(UNKNOWN_PHRASE) == 1
    assert result["lay"] is None
    assert "Linux uses the supplied path" in notes
    assert "Windows uses drive-letter paths and ACL permissions" in notes
    assert "macOS uses POSIX paths and permissions" in notes


def test_text_and_json_include_os_notes_and_keep_existing_fields():
    result = _audit_for_platform("linux")
    parsed = json.loads(gguf_audit.render_json(result))

    assert parsed["os"] == "linux"
    assert parsed["notes"] == result["notes"]
    assert {
        "advice", "path", "file_size", "sha256", "pin", "header",
        "control_rows", "findings", "verdict", "lay",
    }.issubset(parsed)
    text = gguf_audit.render_text(result)
    assert "detected OS: linux" in text
    assert "Linux uses the supplied path" in text


def test_unknown_os_text_does_not_render_a_recommendation():
    result = _audit_for_platform("unknown")

    text = gguf_audit.render_text(result)
    assert UNKNOWN_PHRASE in text
    assert "Suits someone who wants to verify" not in text
