"""Read-only Linux hardware probing for heterogeneous local inference (advice only)."""

import os
import re
import json
import sys
import subprocess

OPTANE_MODEL_RE = re.compile(r"optane|mempek|ssdpe21|ssdped1|ssdpek1|p1600x|p4800x|p5800x|900p|905p", re.I)

INTEGRATED_AMD_DEVICE_IDS = frozenset({"13c0", "164e", "15bf", "15c8", "150e", "1681", "1636", "1638", "164c", "1506", "1900", "1114"})

INTEL_DISCRETE_PREFIXES = ("56", "e20")

NVIDIA_VENDOR = "10de"
AMD_VENDOR = "1002"
INTEL_VENDOR = "8086"

TIER_LAY = {
    "optane_cold_experts": {
        "what": "An Intel Optane drive can hold the cold MoE experts that do not fit in VRAM or RAM, because it answers small random reads in about 10 microseconds, far faster than normal flash.",
        "pros": "Much lower random-read latency than NAND SSDs, much higher write endurance than NAND flash, and small used Optane sticks (16 to 118 GB) are cheap secondhand.",
        "cons": "Small capacity per drive (often 16 to 118 GB), lower sequential speed than a modern NVMe, and if it is already used as swap you would have to change that yourself first.",
        "who": "People with spare Optane drives running MoE models bigger than their RAM who want the lowest possible random-read latency for cold expert fetches.",
    },
    "nvme_cold_experts": {
        "what": "A fast NVMe drive can hold cold MoE experts and prefix snapshots that are read back when needed during inference.",
        "pros": "Large and cheap, high sequential reads, already in most PCs so no extra hardware is needed to get started with cold expert offloading.",
        "cons": "Random small reads are slower than Optane or RAM, so every cold expert read costs decode speed and adds latency to the token generation loop.",
        "who": "People whose model is bigger than VRAM plus RAM and who want to use their existing NVMe drive for cold expert storage without buying new hardware.",
    },
    "igpu_draft": {
        "what": "The integrated GPU built into the CPU sits idle while the discrete GPU works, and could run a small draft model or embeddings.",
        "pros": "Free silicon that is already in the box, frees discrete VRAM for the main model, and requires no additional hardware purchase or installation.",
        "cons": "It shares system RAM bandwidth with the CPU, so if MoE experts are offloaded to the CPU both fight over the same DDR memory and decode can get slower, and mixed-vendor sync adds overhead.",
        "who": "People with an APU or Intel iGPU plus a discrete GPU who want to try a drafter off the main card, measuring before and after to confirm a net speedup.",
    },
    "second_gpu_draft_kv": {
        "what": "A second discrete GPU can be a dedicated coprocessor for the draft model or part of the KV cache.",
        "pros": "Its own VRAM and memory bandwidth, so it does not slow the main GPU, and cheap older cards work well as a draft or KV-cache coprocessor.",
        "cons": "Data crosses PCIe between cards each step, extra power and heat, and engine support for splitting this way varies between inference frameworks.",
        "who": "People with an older spare GPU in a second PCIe slot who want to dedicate it to draft-model inference or KV-cache offloading for their main card.",
    },
}


def default_runner(argv):
    """Run a command and return stdout on success, or None on failure."""
    try:
        result = subprocess.run(
            argv, shell=False, capture_output=True, text=True, timeout=5, check=False
        )
        if result.returncode == 0:
            return result.stdout
        return None
    except (OSError, subprocess.TimeoutExpired):
        return None


def parse_lsblk_json(text):
    """Parse lsblk JSON output into a list of disk dicts."""
    if text is None:
        return []
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    result = []
    for block in data.get("blockdevices", []):
        name = block.get("name", "")
        if name.startswith("zram") or name.startswith("loop"):
            continue
        model = block.get("model")
        model = model.strip() if isinstance(model, str) else ""
        size_bytes = block.get("size")
        if size_bytes is not None:
            try:
                size_bytes = int(size_bytes)
            except (TypeError, ValueError):
                size_bytes = None
        else:
            size_bytes = None
        rota = block.get("rota")
        if isinstance(rota, bool):
            rotational = rota
        elif rota == "0" or rota == 0:
            rotational = False
        elif rota == "1" or rota == 1:
            rotational = True
        else:
            rotational = False
        transport = block.get("tran")
        transport = transport if isinstance(transport, str) else ""
        result.append({
            "name": name,
            "model": model,
            "size_bytes": size_bytes,
            "rotational": rotational,
            "transport": transport,
        })
    return result


def classify_disk(disk):
    """Classify a disk dict into one of optane, nvme, sata_ssd, hdd, other."""
    model = disk.get("model", "")
    if OPTANE_MODEL_RE.search(model):
        return "optane"
    transport = disk.get("transport", "")
    name = disk.get("name", "")
    if transport == "nvme" or name.startswith("nvme"):
        return "nvme"
    if disk.get("rotational", False):
        return "hdd"
    if transport == "sata":
        return "sata_ssd"
    return "other"


def parse_swaps(text):
    """Parse /proc/swaps text into a list of swap dicts."""
    if not text:
        return []
    lines = text.strip().split("\n")
    result = []
    for i, line in enumerate(lines):
        if i == 0:
            continue
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        name = parts[0]
        stype = parts[1]
        try:
            size_kib = int(parts[2])
        except (ValueError, IndexError):
            continue
        try:
            used_kib = int(parts[3])
        except (ValueError, IndexError):
            continue
        try:
            priority = int(parts[4])
        except (ValueError, IndexError):
            continue
        result.append({
            "name": name,
            "type": stype,
            "size_kib": size_kib,
            "used_kib": used_kib,
            "priority": priority,
        })
    return result


def read_drm_cards(sys_root="/sys"):
    """Read DRM card information from sysfs."""
    drm_dir = os.path.join(sys_root, "class", "drm")
    if not os.path.isdir(drm_dir):
        return []
    try:
        entries = os.listdir(drm_dir)
    except OSError:
        return []
    card_pattern = re.compile(r"^card\d+$")
    cards = []
    for entry in entries:
        if not card_pattern.match(entry):
            continue
        cards.append(entry)
    cards.sort()
    result = []
    for card in cards:
        card_path = os.path.join(drm_dir, card)
        driver = ""
        try:
            driver_link = os.path.join(card_path, "device", "driver")
            if os.path.exists(driver_link):
                driver = os.path.basename(os.path.realpath(driver_link))
        except OSError:
            pass
        vendor_id = ""
        try:
            with open(os.path.join(card_path, "device", "vendor"), "r") as f:
                raw = f.read().strip()
                vendor_id = raw.replace("0x", "").lower()
        except (OSError, ValueError):
            pass
        device_id = ""
        try:
            with open(os.path.join(card_path, "device", "device"), "r") as f:
                raw = f.read().strip()
                device_id = raw.replace("0x", "").lower()
        except (OSError, ValueError):
            pass
        pci_slot = ""
        try:
            device_link = os.path.join(card_path, "device")
            if os.path.exists(device_link):
                pci_slot = os.path.basename(os.path.realpath(device_link))
        except OSError:
            pass
        vram_total_bytes = None
        try:
            with open(os.path.join(card_path, "device", "mem_info_vram_total"), "r") as f:
                vram_total_bytes = int(f.read().strip())
        except (OSError, ValueError):
            pass
        result.append({
            "card": card,
            "driver": driver,
            "vendor_id": vendor_id,
            "device_id": device_id,
            "pci_slot": pci_slot,
            "vram_total_bytes": vram_total_bytes,
        })
    return result


def parse_nvidia_smi(text):
    """Parse nvidia-smi CSV output into a list of GPU dicts."""
    if text is None:
        return []
    result = []
    lines = text.strip().split("\n")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        name = parts[0]
        memory_mib = None
        try:
            memory_mib = int(parts[1])
        except (ValueError, TypeError):
            pass
        bus_id = parts[2]
        result.append({
            "name": name,
            "memory_mib": memory_mib,
            "bus_id": bus_id,
        })
    return result


def classify_gpus(cards, nvidia=None):
    """Classify DRM cards into discrete or integrated GPUs."""
    if nvidia is None:
        nvidia = []
    result = []
    nvidia_idx = 0
    for card in cards:
        driver = card.get("driver", "")
        if not driver:
            continue
        vendor_id = card.get("vendor_id", "")
        device_id = card.get("device_id", "")
        vram_total_bytes = card.get("vram_total_bytes")
        if vendor_id == NVIDIA_VENDOR:
            vendor = "nvidia"
            kind = "discrete"
        elif vendor_id == AMD_VENDOR:
            vendor = "amd"
            if device_id in INTEGRATED_AMD_DEVICE_IDS or (
                vram_total_bytes is not None and vram_total_bytes <= 2 * 1024**3
            ):
                kind = "integrated"
            else:
                kind = "discrete"
        elif vendor_id == INTEL_VENDOR:
            vendor = "intel"
            is_discrete = False
            for prefix in INTEL_DISCRETE_PREFIXES:
                if device_id.startswith(prefix):
                    is_discrete = True
                    break
            kind = "discrete" if is_discrete else "integrated"
        else:
            vendor = "other"
            kind = "other"
        name = ""
        if vendor == "nvidia":
            if nvidia_idx < len(nvidia):
                name = nvidia[nvidia_idx].get("name", "")
            nvidia_idx += 1
        elif vendor == "amd" and device_id == "13c0":
            name = "AMD Radeon 610M (Granite Ridge iGPU)"
        result.append({
            "card": card.get("card", ""),
            "driver": driver,
            "vendor": vendor,
            "kind": kind,
            "name": name,
            "device_id": device_id,
        })
    return result


def probe(sys_root="/sys", proc_root="/proc", runner=None, platform=None):
    """Run all hardware probes and return a combined result dict."""
    if platform is None:
        platform = sys.platform
    if runner is None:
        runner = default_runner
    notes = []
    if not platform.startswith("linux"):
        return {
            "platform": platform,
            "disks": [],
            "swaps": [],
            "gpus": [],
            "notes": ["hardware probe only runs on Linux"],
        }
    # Disks
    lsblk_out = runner(["lsblk", "-d", "-b", "-J", "-o", "NAME,MODEL,SIZE,ROTA,TRAN"])
    if lsblk_out is None:
        notes.append("lsblk not available")
        disks = []
    else:
        disks = parse_lsblk_json(lsblk_out)
    # Swaps
    swaps = []
    try:
        with open(os.path.join(proc_root, "swaps"), "r") as f:
            swaps_text = f.read()
        swaps = parse_swaps(swaps_text)
    except OSError:
        notes.append("could not read /proc/swaps")
    # Mark disks in swap
    swap_names = set()
    for s in swaps:
        swap_names.add(s["name"])
    for disk in disks:
        dev_path = "/dev/" + disk["name"]
        in_swap = False
        for sname in swap_names:
            rest = sname[len(dev_path):] if sname.startswith(dev_path) else None
            if sname == dev_path or (rest is not None and (rest.startswith("p") or rest.isdigit())):
                in_swap = True
                break
        disk["in_swap"] = in_swap
        disk["class"] = classify_disk(disk)
    # GPUs
    nvidia_out = runner(["nvidia-smi", "--query-gpu=name,memory.total,pci.bus_id", "--format=csv,noheader,nounits"])
    if nvidia_out is None:
        notes.append("nvidia-smi not available")
        nvidia_list = []
    else:
        nvidia_list = parse_nvidia_smi(nvidia_out)
    cards = read_drm_cards(sys_root)
    gpus = classify_gpus(cards, nvidia=nvidia_list)
    return {
        "platform": platform,
        "disks": disks,
        "swaps": swaps,
        "gpus": gpus,
        "notes": notes,
    }


def recommend(probe_result, cpu_offload_experts=True):
    """Generate recommendations based on probe results."""
    recs = []
    disks = probe_result.get("disks", [])
    gpus = probe_result.get("gpus", [])
    # Optane drives
    for disk in disks:
        if disk.get("class") == "optane":
            model = disk.get("model", "")
            size_bytes = disk.get("size_bytes")
            if size_bytes is not None:
                size_gb = size_bytes / 1e9
                detail = "Model: {}, Size: {:.1f} GB".format(model, size_gb)
            else:
                detail = "Model: {}, Size: unknown".format(model)
            warning = ""
            if disk.get("in_swap"):
                warning = "currently used as swap; Saint will not change that, you would have to free it yourself first"
            recs.append({
                "tier": "optane_cold_experts",
                "device": "/dev/" + disk.get("name", ""),
                "detail": detail,
                "warning": warning,
                "lay": dict(TIER_LAY["optane_cold_experts"]),
            })
    # NVMe drives
    for disk in disks:
        if disk.get("class") == "nvme":
            model = disk.get("model", "")
            size_bytes = disk.get("size_bytes")
            if size_bytes is not None:
                size_gb = size_bytes / 1e9
                detail = "Model: {}, Size: {:.1f} GB".format(model, size_gb)
            else:
                detail = "Model: {}, Size: unknown".format(model)
            warning = ""
            if disk.get("in_swap"):
                warning = "currently used as swap; Saint will not change that, you would have to free it yourself first"
            recs.append({
                "tier": "nvme_cold_experts",
                "device": "/dev/" + disk.get("name", ""),
                "detail": detail,
                "warning": warning,
                "lay": dict(TIER_LAY["nvme_cold_experts"]),
            })
    # iGPU draft
    discrete_gpus = [g for g in gpus if g.get("kind") == "discrete"]
    integrated_gpus = [g for g in gpus if g.get("kind") == "integrated"]
    if len(discrete_gpus) >= 1 and len(integrated_gpus) >= 1:
        for gpu in integrated_gpus:
            gpu_name = gpu.get("name", "") or gpu.get("driver", "")
            detail = "GPU: {}".format(gpu_name)
            warning = ""
            if cpu_offload_experts:
                warning = "shares system DDR memory bandwidth with the CPU-offloaded MoE experts; a drafter here competes with the expert path, so measure before keeping it"
            recs.append({
                "tier": "igpu_draft",
                "device": "/dev/dri/" + gpu.get("card", ""),
                "detail": detail,
                "warning": warning,
                "lay": dict(TIER_LAY["igpu_draft"]),
            })
    # Second GPU draft/KV
    if len(discrete_gpus) >= 2:
        for gpu in discrete_gpus[1:]:
            gpu_name = gpu.get("name", "") or gpu.get("driver", "")
            detail = "GPU: {}".format(gpu_name)
            recs.append({
                "tier": "second_gpu_draft_kv",
                "device": "/dev/dri/" + gpu.get("card", ""),
                "detail": detail,
                "warning": "",
                "lay": dict(TIER_LAY["second_gpu_draft_kv"]),
            })
    return recs


def summarize(probe_result):
    """Summarize probe results into counts."""
    disks = probe_result.get("disks", [])
    gpus = probe_result.get("gpus", [])
    discrete_gpus = sum(1 for g in gpus if g.get("kind") == "discrete")
    integrated_gpus = sum(1 for g in gpus if g.get("kind") == "integrated")
    optane_drives = sum(1 for d in disks if d.get("class") == "optane")
    nvme_drives = sum(1 for d in disks if d.get("class") == "nvme")
    optane_in_swap = sum(1 for d in disks if d.get("class") == "optane" and d.get("in_swap"))
    return {
        "discrete_gpus": discrete_gpus,
        "integrated_gpus": integrated_gpus,
        "optane_drives": optane_drives,
        "nvme_drives": nvme_drives,
        "optane_in_swap": optane_in_swap,
    }


def render_lines(probe_result, recs):
    """Render probe results and recommendations as a list of display lines."""
    summary = summarize(probe_result)
    lines = []
    header = "silicon: {} discrete GPU(s), {} integrated GPU(s), {} Optane drive(s), {} other NVMe drive(s)".format(
        summary["discrete_gpus"],
        summary["integrated_gpus"],
        summary["optane_drives"],
        summary["nvme_drives"],
    )
    lines.append(header)
    for rec in recs:
        lines.append("tier {} on {}: {}".format(rec["tier"], rec["device"], rec["detail"]))
        if rec.get("warning"):
            lines.append("  warning: {}".format(rec["warning"]))
        lay = rec.get("lay", {})
        lines.append("  what: {}".format(lay.get("what", "")))
        lines.append("  pros: {}".format(lay.get("pros", "")))
        lines.append("  cons: {}".format(lay.get("cons", "")))
        lines.append("  who: {}".format(lay.get("who", "")))
    for note in probe_result.get("notes", []):
        lines.append("note: {}".format(note))
    return lines
