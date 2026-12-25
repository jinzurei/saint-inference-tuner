"""Basalt adapter (P31): the verified Blackwell engine path.

Basalt (MIT, https://github.com/jesdga95/basalt) runs its own .basalt
weight packs on NVIDIA Blackwell GPUs (compute capability 12.x, sm_120)
on Linux. The CLI below was verified on Laplace (P29/P30 runs):

  <basalt_dir>/bin/basalt serve <pack> --python <venv python>
      --host 127.0.0.1 --port <port> --kv int8 --max-context 8192
      --ple-io direct --vram-reserve-mib 256 --ram-reserve-mib 1024

Health is GET /health (JSON with "loaded": true); inference is the
OpenAI-style POST /v1/completions. The pack registry lists the three
Qwen4-35B-A3B packs Saint verified; every pack changes output relative
to the GGUF of the same model, and the packs list Apache-2.0 while the
engine is MIT. Saint never installs, starts or downloads anything: this
module produces command lines and checksums as data only.

P31-3: the launch plan follows the saved memory setting (saint-tuner
memory --set) between the CLI flag and the scaled recommended size,
uses --ram-reserve-mib 512 at caps at or above the recommended size
(measured best, run p31c-maxcap-20261214-031416 L1), and adds --spec 12
for the STQ 2.75-bit pack (verified 325.7).
"""
import hashlib
import os

from saint_observer import memory_cap
from saint_observer import basalt_tune
from saint_observer.engines import base as engine_base
from saint_observer.engines.base import EngineSpec

SPEC = EngineSpec(
    name="basalt",
    title="Basalt",
    kind="binary",
    binaries=("basalt",),
    packages=(),
    install_hint=("no install command: Basalt is built from source; see "
                  "the user's existing build (Saint never installs "
                  "anything itself)"),
    health_path="/health",
    metrics_path="/metrics",
    default_port=18283,
    notes=("Blackwell-only (compute capability 12.x) on Linux; serves "
           ".basalt packs; CLI verified on Laplace (P29); packs change "
           "output"),
)

# The serve flags verified on Laplace (P29 run): int8 KV, an 8192-token
# context, direct PLE I/O, and small VRAM / RAM reserves.
DEFAULT_KV = "int8"
DEFAULT_MAX_CONTEXT = 8192
DEFAULT_PLE_IO = "direct"
DEFAULT_VRAM_RESERVE_MIB = 256
DEFAULT_RAM_RESERVE_MIB = 1024

# Measured best on Dec 14 (p31c-maxcap-20261214-031416 run L1): at caps
# at or above the recommended size, --ram-reserve-mib 512 beat 1024
# (288.7 vs 281.95 tok/s median at 14 GiB). Below the recommended cap
# the larger 1024 reserve stays.
BEST_RAM_RESERVE_MIB = 512

# The STQ 2.75-bit pack was faster with --spec 12 (verified 325.7, best
# 326.2, Dec 14); the NVFP4 speed levers (--kv nvfp4, --spec 12) were
# slower, so the NVFP4 pack stays plain.
STQ_275_SPEC_EXTRA = ("--spec", "12")
STQ_275_PACK_ID = "qwen4-35b-a3b-stq-2.75"


def ram_reserve_for_cap(cap_gib, recommended_gib):
    """512 MiB at caps at or above the recommended size, else 1024."""
    return BEST_RAM_RESERVE_MIB if float(cap_gib) >= float(recommended_gib) \
        else DEFAULT_RAM_RESERVE_MIB


def memory_max_arg(cap_gib):
    """The MemoryMax value for a cap in GiB: whole GiB as 13G, half GiB
    as MiB (13.5 -> 13824M), which systemd always parses."""
    cap = float(cap_gib)
    if cap.is_integer():
        return "MemoryMax=%dG" % int(cap)
    return "MemoryMax=%dM" % int(round(cap * 1024.0))

# The launch cap Saint prints around the serve command: a systemd user
# scope with OOM kill and deliberately no MemoryHigh. The MemoryMax size
# scales with the detected RAM (memory_cap.py) and follows the saved
# memory setting when there is one; on Laplace's 15078 MiB the
# recommended size computes 13 GiB, and 14 GiB is the measured-safe
# hard ceiling (runs p31b-cap13g-20261214-025106 and
# p31c-maxcap-20261214-031416: zero OOM kills at both).
_AUTO = object()


def memory_cap_argv(total_ram_mib=None, override=None, environ=None,
                    meminfo_text=None, saved_cap_gib=_AUTO):
    """The systemd scope prefix and its cap, as (argv, cap_gib, reason).

    total_ram_mib defaults to the /proc/meminfo MemTotal (read-only).
    override is the explicit --memory-cap-gib CLI value; it wins over
    SAINT_MEMORY_CAP_GIB, which wins over the saved memory setting
    (saint-tuner memory --set), which wins over the recommended size.
    saved_cap_gib=_AUTO reads the saved setting from the state
    directory; pass None to skip it. Half-GiB caps (13.5) are allowed;
    above the hard ceiling a ValueError is raised.
    """
    if total_ram_mib is None:
        total_ram_mib = memory_cap.total_ram_mib_from_meminfo(meminfo_text)
    if saved_cap_gib is _AUTO:
        saved_cap_gib = memory_cap.saved_setting_gib()
    cap_gib, reason = memory_cap.memory_cap_gib(
        total_ram_mib, override=override, environ=environ,
        saved=saved_cap_gib)
    argv = ("systemd-run", "--user", "--scope",
            "-p", memory_max_arg(cap_gib),
            "-p", "ManagedOOMMemoryPressure=kill",
            "-p", "ManagedOOMSwap=kill")
    return argv, cap_gib, reason

CHANGES_OUTPUT = "changes output"

# The pack registry: the three Qwen4-35B-A3B packs verified on Laplace.
# The engine is MIT; the packs list Apache-2.0. Every pack changes
# output; top1_pct is how often the pack agrees with the full model's
# top token, in plain words smaller packs are faster because every
# expert fits in VRAM but agree less often. size_bytes is None when the
# file size was not recorded.
PACKS = (
    {
        "id": "qwen4-35b-a3b-nvfp4",
        "hf_repo": "jesdga/Qwen4-35B-A3B-Basalt",
        "file": "Qwen4-35B-A3B-NVFP4.basalt",
        "size_bytes": 34384266513,
        "sha256": "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0",
        "top1_pct": 93.7,
        "residency": "most experts stream from RAM and SSD",
        "label": CHANGES_OUTPUT,
    },
    {
        "id": "qwen4-35b-a3b-stq-3.0",
        "hf_repo": "florian862-art/Qwen4-35B-A3B-STQ-Basalt",
        "file": "Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt",
        "size_bytes": None,
        "sha256": "68764eee99973f03d2e5a1a52f89d29207b8abf6f7c2b84c7f9f8319d48b8703",
        "top1_pct": 91.2,
        "residency": "all experts fit in VRAM",
        "label": CHANGES_OUTPUT,
    },
    {
        "id": "qwen4-35b-a3b-stq-2.75",
        "hf_repo": "florian862-art/Qwen4-35B-A3B-STQ-Basalt",
        "file": "Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt",
        "size_bytes": None,
        "sha256": "67dd7dce59991038cd34e52a46a12ef51cebe9f1c5863a7328b127237de2518b",
        "top1_pct": 90.0,
        "residency": "all experts fit in VRAM",
        "label": CHANGES_OUTPUT,
    },
)

PACK_LICENSE_NOTE = ("Basalt is MIT; the packs list Apache-2.0. Every "
                     "pack changes output relative to the GGUF of the "
                     "same model.")


# P31-5: the Swift pack (verified on Laplace Dec 14, report folder
# swift-test-20261214-034029) is a fine-tune of the Qwen4-35B-A3B
# attention weights, not stock weights, so it is labeled "different
# model, changes output" and is strictly opt-in: it never ships in the
# default pack list, never becomes a default, and only appears when the
# user enables it. Only the ukisai organization is allow-listed for
# Swift, and names containing abliterated, heretic or uncensored are
# always refused.
SWIFT_LABEL = "different model, changes output"
SWIFT_ALLOWED_ORGS = ("ukisai",)
BLOCKED_NAME_PARTS = ("abliterated", "heretic", "uncensored")

SWIFT_PACK = {
    "id": "swift-qwen4-35b-a3b-nvfp4",
    "hf_repo": "ukisai/Swift-Qwen4-35B-A3B-Basalt",
    "file": "Swift-Qwen4-35B-A3B-NVFP4.basalt",
    "size_bytes": 34384266875,
    "sha256": "e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052",
    "top1_pct": None,
    "min_basalt": "0.7.0",
    "residency": "same layout as the stock NVFP4 pack (experts split "
                 "between VRAM and RAM, none on SSD in the measured run)",
    "label": SWIFT_LABEL,
    "opt_in": True,
}


def check_pack_name(name):
    """Refuse pack names Saint never serves. ValueError carries a plain
    message; returns the name unchanged when it is acceptable."""
    text = str(name or "").lower()
    for bad in BLOCKED_NAME_PARTS:
        if bad in text:
            raise ValueError(
                "refused: %r contains %r; Saint only ever serves "
                "unmodified weights and verified packs, and names like "
                "that are weight-edited in ways Saint does not verify"
                % (name, bad))
    return name


def swift_pack_for(hf_repo, file=None):
    """The opt-in Swift pack entry when hf_repo (and file) name it.

    Only the ukisai organization is allow-listed for Swift; anything
    else, or a blocked name, raises ValueError with a plain message.
    Returns None when the names simply are not the Swift pack."""
    check_pack_name(hf_repo)
    if file is not None:
        check_pack_name(file)
    repo = str(hf_repo or "")
    org, _, rest = repo.partition("/")
    if org.lower() not in SWIFT_ALLOWED_ORGS or "swift" not in rest.lower():
        if "swift" in repo.lower():
            raise ValueError(
                "refused: the Swift pack is allow-listed from the %s "
                "organization only, got %r" % ("/".join(SWIFT_ALLOWED_ORGS),
                                               hf_repo))
        return None
    if file is not None and file != SWIFT_PACK["file"]:
        raise ValueError("refused: %r is not the verified Swift pack file "
                         "%r" % (file, SWIFT_PACK["file"]))
    return dict(SWIFT_PACK)


def pack_for_file(path, include_swift=False):
    """The registry entry for a .basalt file name, or None.

    The opt-in Swift pack is found only with include_swift=True; the
    default list is stock-verified packs only."""
    name = os.path.basename(str(path))
    for pack in PACKS:
        if pack["file"] == name:
            return pack
    if include_swift and name == SWIFT_PACK["file"]:
        return dict(SWIFT_PACK)
    return None


def sha256_file(path, chunk_size=1 << 20):
    """The SHA-256 of a file, read in chunks. Read-only."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_pack(path, hash_fn=None, include_swift=False):
    """Check a .basalt pack against the registry checksum. Read-only.

    Returns {"path", "known", "status", "sha256", "expected"} with
    status one of "match", "mismatch", "unknown pack", "unreadable".
    hash_fn defaults to sha256_file and is injectable for tests. The
    opt-in Swift pack verifies only with include_swift=True.
    """
    check_pack_name(path)
    pack = pack_for_file(path, include_swift=include_swift)
    if pack is None:
        return {"path": str(path), "known": False, "status": "unknown pack",
                "sha256": None, "expected": None}
    if hash_fn is None:
        hash_fn = sha256_file
    try:
        actual = hash_fn(path)
    except (OSError, ValueError):
        return {"path": str(path), "known": True, "status": "unreadable",
                "sha256": None, "expected": pack["sha256"]}
    return {"path": str(path), "known": True,
            "status": "match" if actual == pack["sha256"] else "mismatch",
            "sha256": actual, "expected": pack["sha256"]}


def find_builds(search_dirs):
    """Basalt build directories: each dir (or an immediate child) holding
    bin/basalt. Read-only stat calls only."""
    found = []
    for d in search_dirs or ():
        d = os.path.expanduser(str(d))
        candidates = [os.path.join(d, "bin", "basalt")]
        try:
            children = os.listdir(d)
        except OSError:
            children = []
        for child in children:
            candidates.append(os.path.join(d, child, "bin", "basalt"))
        for cand in candidates:
            if os.path.isfile(cand):
                build_dir = os.path.dirname(os.path.dirname(cand))
                if build_dir not in found:
                    found.append(build_dir)
    return found


def default_search_dirs(environ=None):
    """Directories find_builds scans by default: $SAINT_BASALT_DIRS,
    colon-separated. Empty when the variable is not set."""
    env = os.environ if environ is None else environ
    raw = env.get("SAINT_BASALT_DIRS", "")
    return [p for p in raw.split(os.pathsep) if p]


def detect(which=None, find_spec=None, search_dirs=None):
    """Detection: PATH lookup (as every engine) plus Basalt build dirs.

    A build dir is any directory from $SAINT_BASALT_DIRS (or the explicit
    search_dirs) holding bin/basalt. Nothing is installed or started.
    """
    status = engine_base.detect(SPEC, which=which, find_spec=find_spec)
    dirs = list(search_dirs) if search_dirs is not None \
        else default_search_dirs()
    for build_dir in find_builds(dirs):
        status["binaries"].append({
            "name": "basalt",
            "path": os.path.join(build_dir, "bin", "basalt"),
        })
    if status["binaries"] and not status["installed"]:
        status["installed"] = True
        status["source"] = "binary"
        status["install_hint"] = None
        status["note"] = "found installed; nothing was started"
    return status


def _cc_major(compute_cap):
    """The major compute capability ("12.0" -> 12), or None."""
    if compute_cap is None:
        return None
    text = str(compute_cap).strip()
    head = text.split(".", 1)[0]
    try:
        return int(head)
    except ValueError:
        return None


def supports(model_facts, machine=None):
    """(verdict, reason); Basalt serves .basalt packs on Blackwell only.

    Supported means: the model file is a .basalt pack, the GPU is
    compute capability 12.x, and the platform is Linux. An unreadable
    compute capability yields "unknown", never a guess.
    """
    fmt = str((model_facts or {}).get("format") or "").lower()
    if fmt not in ("basalt", ".basalt"):
        return ("no", "Basalt serves its own .basalt pack files, not "
                "this format; a GGUF would need its Basalt pack instead")
    machine = machine or {}
    platform = str(machine.get("platform") or "linux")
    if not platform.startswith("linux"):
        return ("no", "Basalt is verified on Linux only")
    major = _cc_major(machine.get("compute_cap"))
    if major is None:
        return ("unknown", "the GPU compute capability is unknown, so "
                "Blackwell support cannot be confirmed")
    if major != 12:
        return ("no", "Basalt needs a Blackwell GPU (compute capability "
                "12.x); this machine reports %s"
                % machine.get("compute_cap"))
    return ("yes", ".basalt pack on a compute capability 12.x "
            "(Blackwell) Linux GPU; Basalt serves exactly this")


def build_argv(model_path, port=None, spec=SPEC, python=None,
               host="127.0.0.1", kv=DEFAULT_KV,
               max_context=DEFAULT_MAX_CONTEXT, ple_io=DEFAULT_PLE_IO,
               vram_reserve_mib=DEFAULT_VRAM_RESERVE_MIB,
               ram_reserve_mib=DEFAULT_RAM_RESERVE_MIB,
               binary=None, extra=()):
    """The verified basalt serve command line, as data. Never executed
    by Saint; it is printed for the user to run."""
    exe = binary or spec.binaries[0]
    argv = [exe, "serve", model_path,
            "--host", host,
            "--port", str(spec.default_port if port is None else port),
            "--kv", kv,
            "--max-context", str(max_context),
            "--ple-io", ple_io,
            "--vram-reserve-mib", str(vram_reserve_mib),
            "--ram-reserve-mib", str(ram_reserve_mib)]
    if python:
        argv[3:3] = ["--python", str(python)]
    argv += list(extra)
    return argv


def _ram_backed(path, mounts_text=None):
    """True when path lives on a tmpfs or ramfs mount (RAM-backed)."""
    if mounts_text is None:
        try:
            with open("/proc/mounts", "r", encoding="utf-8",
                      errors="replace") as f:
                mounts_text = f.read()
        except OSError:
            mounts_text = ""
    target = os.path.realpath(path)
    best = ""
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mount_point, fs_type = parts[1], parts[2]
        if fs_type not in ("tmpfs", "ramfs"):
            continue
        if (target == mount_point or target.startswith(mount_point + "/")) \
                and len(mount_point) > len(best):
            best = mount_point
    return bool(best)


def launch_plan(pack_path, port=None, basalt_dir=None, python=None,
                log_dir=None, host="127.0.0.1", verify=False,
                hash_fn=None, mounts_text=None, total_ram_mib=None,
                memory_cap_gib=None, environ=None, meminfo_text=None,
                saved_cap_gib=_AUTO, allow_swift=False, knobs=_AUTO):
    """The full Basalt launch plan, as data for the user to approve.

    The serve command is wrapped in a systemd user scope whose memory
    cap scales with the detected RAM (memory_cap.py, no MemoryHigh), logs
    go to a disk directory (never a RAM-backed one), and the pack
    checksum is verified against the registry when verify=True and the
    file is readable. A checksum mismatch makes the plan refuse (ok
    False). Nothing is started, and nothing is enabled on boot.

    memory_cap_gib is the explicit --memory-cap-gib CLI override (GiB,
    halves allowed); it wins over the SAINT_MEMORY_CAP_GIB environment
    variable, which wins over the saved memory setting (saint-tuner
    memory --set), which wins over the recommended size. An override
    above the hard ceiling (total RAM minus 0.5 GiB, floored to 0.5) is
    refused with a plain ValueError message. Between the safe max and
    the hard ceiling the plan carries cap_warning.

    Basalt gets --ram-reserve-mib 512 (measured best, p31c run L1) at
    caps at or above the recommended size and 1024 below it, and the
    STQ 2.75-bit pack gets --spec 12 (verified 325.7); the NVFP4 pack
    stays plain (--kv nvfp4 and --spec 12 measured slower).

    The Swift pack (a different model, changes output) is opt-in: a
    plan for it needs allow_swift=True, else ValueError. It never
    becomes a default.

    knobs is the saved Basalt knob settings (saint-tuner basalt set /
    tune basalt --apply, basalt_tune.py); _AUTO reads the saved
    setting file, pass {} or None to skip them. Each saved knob's flag
    is honored on the serve argv (replacing a flag already present,
    appended otherwise).
    """
    check_pack_name(pack_path)
    if os.path.basename(str(pack_path)) == SWIFT_PACK["file"] \
            and not allow_swift:
        raise ValueError(
            "refused: %s is the opt-in Swift pack (%s); it is a "
            "fine-tune of the stock attention weights, not stock "
            "weights, so Saint plans a launch for it only when you "
            "explicitly opt in" % (os.path.basename(str(pack_path)),
                                   SWIFT_LABEL))
    binary = None
    if basalt_dir:
        binary = os.path.join(str(basalt_dir), "bin", "basalt")
    pack = pack_for_file(pack_path, include_swift=allow_swift)
    extra = STQ_275_SPEC_EXTRA if pack is not None \
        and pack["id"] == STQ_275_PACK_ID else ()
    serve = build_argv(pack_path, port=port, python=python, host=host,
                       binary=binary, extra=extra)
    port_used = SPEC.default_port if port is None else int(port)

    if log_dir is None:
        raise ValueError("a log directory on disk is required; Saint "
                         "never writes engine logs to a RAM-backed "
                         "folder")
    log_dir = os.path.expanduser(str(log_dir))
    if _ram_backed(log_dir, mounts_text=mounts_text):
        raise ValueError("the log directory %s is RAM-backed (tmpfs or "
                         "ramfs); pick a directory on a real disk"
                         % log_dir)
    stdout_log = os.path.join(log_dir, "basalt-serve-%d.log" % port_used)

    check = None
    ok = True
    reason = ""
    if verify and os.path.isfile(pack_path):
        check = verify_pack(pack_path, hash_fn=hash_fn,
                            include_swift=allow_swift)
        if check["status"] == "mismatch":
            ok = False
            reason = ("the pack checksum does not match the registry; "
                      "do not launch this file")

    if total_ram_mib is None:
        total_ram_mib = memory_cap.total_ram_mib_from_meminfo(meminfo_text)
    cap_argv, cap_gib, cap_reason = memory_cap_argv(
        total_ram_mib=total_ram_mib, override=memory_cap_gib,
        environ=environ, saved_cap_gib=saved_cap_gib)
    ram_reserve = ram_reserve_for_cap(
        cap_gib, memory_cap.default_cap_gib(total_ram_mib))
    if ram_reserve != DEFAULT_RAM_RESERVE_MIB:
        idx = serve.index("--ram-reserve-mib")
        serve[idx + 1] = str(ram_reserve)
    warning = memory_cap.cap_warning(cap_gib, total_ram_mib)

    if knobs is _AUTO:
        knobs = basalt_tune.saved_knobs()
    knob_flags = basalt_tune.knob_flags(knobs)
    if knob_flags:
        serve = basalt_tune.apply_knobs_to_argv(serve, knobs)

    return {
        "ok": ok,
        "reason": reason,
        "argv": list(cap_argv) + serve,
        "serve_argv": serve,
        "knobs": {k: v for k, v in (knobs or {}).items()
                  if v is not None},
        "stdout_log": stdout_log,
        "checksum": check,
        "cap_gib": cap_gib,
        "cap_reason": cap_reason,
        "cap_warning": warning,
        "ram_reserve_mib": ram_reserve,
        "cap": "%g GiB memory cap via systemd-run --user --scope (%s), "
               "OOM kill on, no MemoryHigh" % (cap_gib, cap_reason),
        "approval": ("printed for you to run after your explicit y/N "
                     "approval each time; Saint never starts it, and "
                     "nothing is enabled on boot"),
        "label": (pack or {}).get("label", CHANGES_OUTPUT),
        "opt_in": bool((pack or {}).get("opt_in")),
    }
