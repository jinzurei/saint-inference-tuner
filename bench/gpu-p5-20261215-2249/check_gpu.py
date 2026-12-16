#!/usr/bin/env python3
"""Pre-run GPU, game-process, and port safety check for P5/P6. Read-only."""
import argparse
import os
import socket
import subprocess
import sys


def ancestors():
    out = {os.getpid()}
    pid = os.getppid()
    while pid > 1 and pid not in out:
        out.add(pid)
        try:
            with open(f"/proc/{pid}/stat") as f:
                pid = int(f.read().split()[3])
        except Exception:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    a = ap.parse_args()
    free_mib = int(subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.strip().splitlines()[0])
    if free_mib < 14336:
        print(f"GPU free {free_mib} MiB < 14336 MiB; refusing to start", file=sys.stderr)
        return 3
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout.strip()
    if apps:
        print(f"GPU compute apps present: {apps}; refusing to start", file=sys.stderr)
        return 3
    skip = ancestors()
    needles = ("steam", "minecraft", "wine", "proton", "gamescope", "java")
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) in skip:
            continue
        try:
            with open(f"/proc/{entry}/comm") as f:
                comm = f.read().strip().lower()
            with open(f"/proc/{entry}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\x00", b" ").decode(errors="replace").lower()
        except Exception:
            continue
        for n in needles:
            if n in comm or n in cmd:
                print(f"Game-like process {entry} ({comm}) matches '{n}'; refusing to start", file=sys.stderr)
                return 4
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("127.0.0.1", a.port))
    except OSError as e:
        print(f"Port {a.port} unavailable: {e}; refusing to start", file=sys.stderr)
        return 7
    finally:
        s.close()
    print(f"SAFE free_vram_mib={free_mib} port={a.port}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
