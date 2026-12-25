import io
import os
import struct
import sys
import tempfile
import contextlib
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
for _p in (SRC, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import test_tmproot  # noqa: F401,E402
from saint_observer import cli, share_profile as sp, share_card  # noqa: E402


def make_profile(include_hardware=False):
    prof = sp.default_share_profile({"vram_gib": 15.9, "ram_gib": 14.7, "gpu_name": "NVIDIA GeForce RTX 5060 Ti", "os_name": "linux"})
    code = sp.encode_profile(prof, include_hardware_specs=include_hardware)
    return code, sp.decode_profile(code)


def run_cli(argv):
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def test_png_is_valid_1200x1200():
    code, prof = make_profile()
    png = share_card.render_share_card_png(code, prof, sp.profile_to_flags(prof), sp.profile_changes_output(prof), False)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", png[16:24])
    assert (width, height) == (1200, 1200)
    assert len(png) > 10000
    assert png[-8:] == b"IEND\xaeB`\x82"


def test_privacy_default_omits_hardware_and_private_info():
    code, prof = make_profile(False)
    lines = share_card.card_lines(prof, sp.profile_to_flags(prof), sp.profile_changes_output(prof), False)
    text = "\n".join(lines)
    assert "Hardware" not in text
    assert "RTX" not in text and "NVIDIA" not in text
    import socket, getpass
    host = socket.gethostname()
    user = getpass.getuser()
    assert host not in text
    assert user not in text or len(user) < 3
    assert os.path.expanduser("~") not in text
    assert "/home/" not in text
    assert any("Privacy-first" in l for l in lines)


def test_privacy_opt_in_includes_hardware_summary_only():
    code, prof = make_profile(True)
    assert "hardware" in prof
    lines = share_card.card_lines(prof, sp.profile_to_flags(prof), sp.profile_changes_output(prof), True)
    text = "\n".join(lines)
    assert "Hardware" in text
    assert "VRAM" in text
    assert "/home/" not in text
    prof_no_hw = sp.decode_profile(sp.encode_profile(sp.default_share_profile({"vram_gib": 15.9, "ram_gib": 14.7, "gpu_name": "NVIDIA GeForce RTX 5060 Ti", "os_name": "linux"}), include_hardware_specs=False))
    lines_no_hw = share_card.card_lines(prof_no_hw, sp.profile_to_flags(prof_no_hw), sp.profile_changes_output(prof_no_hw), True)
    text_no_hw = "\n".join(lines_no_hw)
    assert "Hardware" not in lines_no_hw
    assert "VRAM" not in text_no_hw


def test_default_card_path_never_overwrites():
    d = tempfile.mkdtemp(prefix="share-card-")
    p1 = share_card.default_card_path(d)
    assert os.path.basename(p1) == "saint-share-card.png"
    open(p1, "wb").write(b"x")
    p2 = share_card.default_card_path(d)
    assert os.path.basename(p2) == "saint-share-card-2.png"


def test_cli_share_without_card_writes_nothing():
    d = tempfile.mkdtemp(prefix="share-card-")
    old = os.getcwd()
    os.chdir(d)
    try:
        rc, out, err = run_cli(["share", "--no-plan"])
    finally:
        os.chdir(old)
    assert rc == 0
    assert os.listdir(d) == []
    assert "Nothing was applied, launched or written by this command." in out
    assert "Share card PNG" not in out


def test_cli_share_card_writes_png_and_prints_path():
    d = tempfile.mkdtemp(prefix="share-card-")
    old = os.getcwd()
    os.chdir(d)
    try:
        rc, out, err = run_cli(["share", "--no-plan", "--card"])
        rc2, out2, err2 = run_cli(["share", "--no-plan", "--card"])
    finally:
        os.chdir(old)
    assert rc == 0 and rc2 == 0
    p = os.path.join(d, "saint-share-card.png")
    assert os.path.isfile(p)
    assert open(p, "rb").read(8) == b"\x89PNG\r\n\x1a\n"
    assert out.count("Share card PNG (copy and paste this image to social media): ") == 1
    assert p in out
    assert os.path.isfile(os.path.join(d, "saint-share-card-2.png"))


def test_cli_share_card_out_refuses_overwrite_and_json():
    d = tempfile.mkdtemp(prefix="share-card-")
    target = os.path.join(d, "mine.png")
    rc, out, err = run_cli(["share", "--no-plan", "--card-out", target])
    assert rc == 0 and os.path.isfile(target)
    before = open(target, "rb").read()
    rc2, out2, err2 = run_cli(["share", "--no-plan", "--card-out", target])
    assert rc2 == 2
    assert "not overwriting" in err2
    assert open(target, "rb").read() == before
    import json
    rc3, out3, err3 = run_cli(["share", "--no-plan", "--json", "--card-out", os.path.join(d, "j.png")])
    assert rc3 == 0
    assert json.loads(out3)["card_png"] == os.path.join(d, "j.png")


def test_share_help_lists_card_flags_without_dashes():
    out_buf = io.StringIO()
    with pytest.raises(SystemExit) as exc, contextlib.redirect_stdout(out_buf):
        cli.main(["share", "--help"])
    assert exc.value.code == 0
    out = out_buf.getvalue()
    assert "--card" in out and "--card-out" in (out if False else out)
    assert "\u2014" not in out and "\u2013" not in out


def test_card_source_and_lines_have_no_em_or_en_dash():
    src_path = os.path.join(SRC, "saint_observer", "share_card.py")
    with open(src_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    assert "\u2014" not in text
    assert "\u2013" not in text
    for include_hardware in (False, True):
        code, prof = make_profile(include_hardware)
        lines = share_card.card_lines(prof, sp.profile_to_flags(prof), sp.profile_changes_output(prof), include_hardware)
        joined = "\n".join(lines)
        assert "\u2014" not in joined
        assert "\u2013" not in joined


def test_default_headline_is_build_specific_name():
    code, prof = make_profile()
    h1, h2 = share_card.headline_lines(prof)
    assert h1 == "%s %s" % (prof["engine"], "MoE" if sp.is_moe_profile(prof) else "Dense")
    assert "Share this build" not in (h1, h2)
    assert "ctx" in h2
    lines = share_card.card_lines(prof, sp.profile_to_flags(prof), sp.profile_changes_output(prof))
    assert "Share this build" not in lines and "as one offline code" not in lines
    assert h1 in lines

def test_card_title_names_the_build():
    code, prof = make_profile()
    assert share_card.headline_lines(prof, "16GB MoE Daily")[0] == "16GB MoE Daily"
    assert share_card.headline_lines(prof, "Alpha | Beta") == ("Alpha", "Beta")
    assert share_card.headline_lines(prof, None, promo=True) == ("Share this build", "as one offline code")
    d = tempfile.mkdtemp(prefix="share-card-")
    target = os.path.join(d, "named.png")
    rc, out, err = run_cli(["share", "--no-plan", "--card-title", "16GB MoE Daily", "--card-out", target])
    assert rc == 0
    assert os.path.isfile(target)
    assert open(target, "rb").read(8) == b"\x89PNG\r\n\x1a\n"
    assert target in out
    plain = os.path.join(d, "plain.png")
    rc2, out2, err2 = run_cli(["share", "--no-plan", "--card-out", plain])
    assert rc2 == 0
    assert open(plain, "rb").read() != open(target, "rb").read()

def test_share_help_lists_card_title():
    out_buf = io.StringIO()
    with pytest.raises(SystemExit) as exc, contextlib.redirect_stdout(out_buf):
        cli.main(["share", "--help"])
    assert exc.value.code == 0
    out = out_buf.getvalue()
    assert "--card-title" in out
