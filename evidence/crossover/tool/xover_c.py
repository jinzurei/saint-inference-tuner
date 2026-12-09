#!/usr/bin/env python3
"""PHASE C COPY of xover.py (Phase C plan): Qwen3-30B-A3B Q4_K_M, phases C -> AA -> DONE, state_c.json / runs_c.jsonl / STATUS_C.md /
analysis/summary_c.json, run ids prefixed C-, per-task memory-floor gate (MemAvailable >= L + 1.5 GiB), Phase C GPU cap. Original xover.py untouched.
+ conditional phase Q3 (THIRD QUANT: unsloth Q3_K_S) after C -> AA, only if the Q4_K_M bracket is still open; GPU cap 9 h total (Phase C <= 3 h);
combined benefit-vs-ratio table (Q6_K Phase A/B + Q4_K_M + Q3_K_S) in summary_c.json / STATUS_C.md.
(2026-12-08): total cap 9 -> 10.5 GPU-h, Phase C cap 4.1 -> 5.6 h (total is binding), run ids get -res<n> after a resume by tool/q3_resume_watcher.py.
tie (CI includes 0) rule: tie ONLY at the lowest Q4_K_M point with decisive wins above -> run Q3; tie anywhere else -> skip Q3 and re-run the ambiguous point(s)
with doubled reps (phase TR, same Q4_K_M gates), then re-evaluate once. Thermal/window/cap pressure: Q3 is sacrificed first; Q4_K_M points and tie re-runs have priority.
Saint direct-I/O crossover driver (approved design, two amendments).

usage:
  xover.py gguf-experts MODEL           expert bytes (mmap'd host experts under -cmoe) from the GGUF header
  xover.py microbench MODEL TAG         non-GPU: O_DIRECT 8-thread read GB/s and mmap fault read GB/s (evicted)
  xover.py smoke                        non-GPU end-to-end pipeline check (CUDA hidden, CPU-only server in a capped scope)
  xover.py drive --start ISO --end ISO  overnight driver: blocks <= 90 min, restore+verify production after each
  xover.py analyze                      recompute analysis/summary.json + STATUS.md from runs.jsonl
Only writes inside $XOVER_ROOT (and, in phase B, <cold-storage>/saint-direct-io). Deletes nothing.
"""
import os, sys, json, time, re, math, random, signal, struct, subprocess, threading, fcntl, mmap, ctypes, hashlib, statistics as st
import urllib.request, datetime as dt

HOME = os.path.expanduser("~")
P = os.environ.get("XOVER_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = f"{P}/llama.cpp-src/bld/bin/llama-server"
SHA_PIN = "0c602eb629d974b6aa6642bb83a98a49a2a172c3"
MODEL_ENC = f"{P}/models/Qwen3-30B-A3B-Q4_K_M.gguf"
MODEL_SHA = "0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5"
MEM_MARGIN_GIB = 1.5
GPU_CAP_TOTAL_S = 10.5 * 3600  # whole experiment. 9 h; (2026-12-08 00:07 MST, Q3 approved): 9 -> 10.5 h
Q3_HOLD = os.environ.get("XOVER_Q3_HOLD") == "1"   #  cond. 4: Q3 is not armed automatically; it waits for the operator's total-cap decision
PHASE_C_CAP_S = 5.6 * 3600     # Q4_K_M phase C + A/A (+TR). 3.0 -> 4.1 h; 4.1 -> 5.6 h so that min(PHASE_C_CAP_S, 10.5 h - Phase A/B 4.922 h = 5.578 h) is set by the 10.5 h total (Q3 itself always used the total)
MODEL_Q3 = f"{P}/models/Qwen3-30B-A3B-Q3_K_S.gguf"; Q3_MARKER = MODEL_Q3 + ".verified"
Q3_SHA = "e0019fd897448d818cb2a5f64356ee6317f6c0718ecf124e48af6c8ff9f2ef5a"
Q3_PLAN = [(7.5, 6), (8.0, 6), (8.5, 6)]; Q3_AUTO = (8.5,)
Q4_PHASES = ("C", "TR")           # Q4_K_M pairs: coarse (C) + doubled-rep tie re-runs (TR)
PAIR_EST_S = 600                 # planning estimate per pair incl. settle/load (Phase A/B median pair wall 302 s, p90 342 s) x safety factor
BUDGET_MARGIN_S = 600            # keep 10 min spare in every budget check
WINDOW_END_MARGIN_S = 15 * 60    # driver exits 15 min before --end
OLD_RUNS = f"{P}/runs.jsonl"
QUANT = {"enc": ("Q4_K_M", "Qwen/Qwen3-30B-A3B-GGUF (official)"), "q3ks": ("Q3_K_S", "unsloth/Qwen3-30B-A3B-GGUF (THIRD-PARTY third quant, imatrix)")}
C_PLAN = [(6.0, 4), (7.5, 6), (8.0, 6), (8.5, 6), (9.0, 6)]   # (cgroup MemoryMax GiB, rounds)
C_AUTO = (7.5, 8.5); AA_L = 8.0; AA_ROUNDS = 4
PLAIN_DIRNAME = "saint-direct-io"
PORT = 18290
PROD_UNIT = f"{HOME}/.config/systemd/user/qwen4.service"
PROD_MD5 = "662be2093aeb956e354c9e656b74fe87"
STATE = f"{P}/state_c.json"; RUNS = f"{P}/runs_c.jsonl"; STATUS_MD = f"{P}/STATUS_C.md"; DLOG = f"{P}/logs/driver.log"
LOCK = f"{P}/driver.lock"; HALT = f"{P}/HALT"; STOPFILE = f"{P}/STOP"
SESS_DIR = f"{HOME}/.local/state/llm-swap/sessions"; SESS_LOG = f"{HOME}/.local/state/llm-swap/session.log"
BLOCK_MAX_S = 90 * 60
GAME_RE = r'\.minecraft|steamapps/common|gamescope|wine|proton|SteamLaunch|overwatch|lutris|heroic|\.exe( |$)'
SEED = 20261206
PROMPT_R1 = f"{P}/tool/prompt_r1.txt"; PROMPT_R2 = f"{P}/tool/prompt_r2.txt"

def now(): return time.time()
def ts(t=None): return dt.datetime.fromtimestamp(t or now()).strftime("%Y-%m-%d %H:%M:%S")
def log(*a):
    line = f"{ts()} " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(DLOG, "a") as f: f.write(line + "\n")
def sh(cmd, timeout=60):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr
def rd(p, default=""):
    try:
        with open(p) as f: return f.read()
    except Exception: return default

# ---------------- GGUF header ----------------
GGML_BLK = {0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),9:(32,36),10:(256,84),11:(256,110),
            12:(256,144),13:(256,176),14:(256,210),15:(256,292),16:(256,66),17:(256,74),18:(256,98),19:(256,50),20:(32,18),
            21:(256,110),22:(256,82),23:(256,136),30:(1,2)}
def gguf_tensors(path):
    return gguf_parse(path)[0]
def gguf_parse(path):
    f = open(path, "rb")
    def u32(): return struct.unpack("<I", f.read(4))[0]
    def u64(): return struct.unpack("<Q", f.read(8))[0]
    def gstr(): n = u64(); return f.read(n).decode("utf-8", "replace")
    SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def skip(t):
        if t in SZ: f.read(SZ[t])
        elif t == 8: gstr()
        elif t == 9:
            at = u32(); n = u64()
            for _ in range(n): skip(at)
        else: raise ValueError(f"gguf type {t}")
    assert f.read(4) == b"GGUF"; ver = u32(); nt = u64(); nkv = u64(); align = 32
    for _ in range(nkv):
        key = gstr(); t = u32()
        if key == "general.alignment" and t == 4: align = u32()
        else: skip(t)
    out = []
    for _ in range(nt):
        name = gstr(); nd = u32(); dims = [u64() for _ in range(nd)]; t = u32(); off = u64()
        ne = 1
        for d in dims: ne *= d
        b, s = GGML_BLK[t]
        out.append((name, t, ne // b * s, off))
    pos = f.tell(); data_off = (pos + align - 1) // align * align
    return out, data_off
def expert_bytes(path):
    return sum(nb for n, t, nb, o in gguf_tensors(path) if "_exps" in n)

# ---------------- page cache (rootless) ----------------
libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
PG = os.sysconf("SC_PAGE_SIZE")
def residency(path):
    fd = os.open(path, os.O_RDONLY); size = os.fstat(fd).st_size
    a = libc.mmap(None, size, 1, 1, fd, 0)
    n = (size + PG - 1) // PG; v = (ctypes.c_ubyte * n)()
    r = libc.mincore(ctypes.c_void_p(a), ctypes.c_size_t(size), v)
    libc.munmap(ctypes.c_void_p(a), ctypes.c_size_t(size)); os.close(fd)
    if r != 0: raise OSError(ctypes.get_errno(), "mincore")
    return sum(x & 1 for x in bytes(v)) / n
def mapped_by_anyone(path):
    hits = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit(): continue
        try:
            if path in rd(f"/proc/{pid}/maps"): hits.append(pid)
        except Exception: pass
    return hits
def evict(path):
    fd = os.open(path, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)

# ---------------- environment probes ----------------
def game_running():
    rc, out, _ = sh(["pgrep", "-af", GAME_RE])
    lines = [l for l in out.splitlines() if "pgrep" not in l and "xover" not in l and "oom_reaper" not in l]
    return lines
def sessions_active():
    try: s = [x for x in os.listdir(SESS_DIR)]
    except Exception: s = []
    return s
def sess_log_lines(): return len(rd(SESS_LOG).splitlines())
def qwen4_active(): return sh(["systemctl", "--user", "is-active", "qwen4.service"])[1].strip() == "active"
def prod_clients():
    rc, out, _ = sh("ss -Htn state established '( sport = :18080 )'")
    return out.strip()
def unit_md5(): return hashlib.md5(open(PROD_UNIT, "rb").read()).hexdigest()
def meminfo():
    m = {}
    for l in rd("/proc/meminfo").splitlines():
        k, v = l.split(":", 1); m[k] = int(v.split()[0]) * 1024
    return m
def temps():
    t = {}
    for h in os.listdir("/sys/class/hwmon"):
        d = f"/sys/class/hwmon/{h}"; n = rd(f"{d}/name").strip()
        try: v = int(rd(f"{d}/temp1_input").strip()) / 1000
        except Exception: continue
        if n == "nvme": t[os.path.basename(os.path.realpath(f"{d}/device"))] = v
        elif n == "k10temp": t["cpu"] = v
    return t
def diskstats():
    d = {}
    for l in rd("/proc/diskstats").splitlines():
        x = l.split()
        if x[2] in ("nvme0n1", "nvme1n1", "dm-0"): d[x[2]] = {"rd_ios": int(x[3]), "rd_sect": int(x[5]), "rd_ms": int(x[6])}
    return d
def gpu():
    rc, out, _ = sh(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.sm,power.draw,clocks_throttle_reasons.active",
                     "--format=csv,noheader,nounits"], timeout=15)
    try:
        u, m, tg, c, pw, thr = [x.strip() for x in out.strip().split(",")]
        return {"util": float(u), "mem_mib": float(m), "temp": float(tg), "sm_mhz": float(c), "power_w": float(pw) if pw[0].isdigit() else None, "throttle": thr}
    except Exception: return {"raw": out.strip()}

# ---------------- production restore / verify ----------------
def prod_verify(restore_running=True):
    """Start qwen4 (on demand only, never enable), verify the exact production config. Returns (ok, report)."""
    rep = {"t": ts()}
    if not qwen4_active():
        sh(["systemctl", "--user", "start", "qwen4.service"], timeout=320)
    ok_h = False
    for _ in range(300):
        try:
            urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=2).read(); ok_h = True; break
        except Exception: time.sleep(1)
    rep["health"] = ok_h
    rep["active"] = sh(["systemctl", "--user", "is-active", "qwen4.service"])[1].strip()
    rep["enabled"] = sh(["systemctl", "--user", "is-enabled", "qwen4.service"])[1].strip()
    rep["md5"] = unit_md5()
    pid = sh(["systemctl", "--user", "show", "-p", "MainPID", "--value", "qwen4.service"])[1].strip()
    argv = rd(f"/proc/{pid}/cmdline").replace("\0", " ")
    env = rd(f"/proc/{pid}/environ").split("\0")
    rep["has_nmax1"] = "--spec-draft-n-max 1 " in argv + " "
    rep["has_nopo"] = "--no-op-offload" in argv
    rep["has_cacheram0"] = re.search(r"--cache-ram 0( |$)", argv) is not None
    rep["ld_preload"] = any(e.startswith("LD_PRELOAD=") for e in env)
    t0 = now()
    try:
        req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions", data=json.dumps(
            {"model": "qwen4", "messages": [{"role": "user", "content": "Count from one to ten in words."}],
             "max_tokens": 24, "temperature": 0, "top_k": 1}).encode(), headers={"Content-Type": "application/json"})
        d = json.loads(urllib.request.urlopen(req, timeout=180).read())
        tm = d.get("timings", {}); rep["probe"] = {k: tm.get(k) for k in ("predicted_n", "draft_n", "draft_n_accepted")}
    except Exception as e: rep["probe"] = f"error {e}"
    time.sleep(1.5)
    j = sh(f"journalctl --user -u qwen4.service --since '@{int(t0) - 5}' --no-pager | grep -oE 'mean len = *[0-9.]+' | tail -1")[1].strip()
    m = re.search(r"([0-9.]+)$", j); rep["draft_mean_len"] = float(m.group(1)) if m else None
    ml = rep["draft_mean_len"]
    rep["ok"] = bool(ok_h and rep["active"] == "active" and rep["enabled"] != "enabled" and rep["md5"] == PROD_MD5 and rep["has_nmax1"]
                     and rep["has_nopo"] and rep["has_cacheram0"] and not rep["ld_preload"] and (ml is not None and 1.6 <= ml <= 2.0))
    if not restore_running and rep["ok"]:
        sh(["systemctl", "--user", "stop", "qwen4.service"], timeout=90); rep["stopped_again"] = True
    return rep["ok"], rep

# ---------------- one run ----------------
class Abort(Exception): pass

def server_argv(model, smoke=False):
    if smoke:
        return [BIN, "-m", model, "-c", "2048", "-np", "1", "-t", "4", "-ngl", "0", "-nr", "--no-warmup", "-fit", "off",
                "--cache-ram", "0", "-lv", "4", "--host", "127.0.0.1", "--port", str(PORT)]
    return [BIN, "-m", model, "-c", "4096", "-np", "1", "-t", "8", "-tb", "8", "-fa", "on", "-ngl", "99", "-cmoe", "-nr", "-lm", "mmap",
            "--no-warmup", "-fit", "off", "--moe-cache-mib", "8192", "--moe-cache-cpu-share", "0", "-b", "2048", "-ub", "2048",
            "--cache-ram", "0", "-lv", "4", "--host", "127.0.0.1", "--port", str(PORT)]

def post(path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

def cg_dir(unit): return f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/saint.slice/saint-xover.slice/{unit}.scope"
def memstat(d):
    s = {}
    for l in rd(f"{d}/memory.stat").splitlines():
        k, v = l.split()
        if k in ("file", "anon", "file_mapped", "pgmajfault", "pgfault", "workingset_refault_file", "workingset_activate_file",
                 "pgscan", "pgsteal", "active_file", "inactive_file", "unevictable"): s[k] = int(v)
    return s

def run_one(spec, sl0, watch=True):
    """spec: id, phase, limit, mode ('0','1','auto'), model ('enc'|'plain'), n1, n2, smoke(bool). Returns result dict."""
    rid = spec["id"]; unit = f"xover-{rid}"; rdir = f"{P}/runs/{rid}"; os.makedirs(rdir, exist_ok=True)
    model = {"enc": MODEL_ENC, "q3ks": MODEL_Q3}.get(spec.get("model", "enc")) or plain_model_path()
    res = dict(spec); res.update({"t_start": ts(), "valid": False, "why": []})
    if mapped_by_anyone(model): raise Abort(f"model still mapped by {mapped_by_anyone(model)}")
    evict(model); r0 = residency(model); res["resident_before"] = r0
    if r0 > 0.005:
        time.sleep(2); evict(model); r0 = residency(model); res["resident_before"] = r0
        if r0 > 0.005: res["why"].append(f"eviction failed {r0:.4f}"); return res
    env = ["env"]
    if spec["mode"] == "auto": env += ["-u", "LLAMA_MOE_CACHE_DIRECT_IO"]
    else: env += [f"LLAMA_MOE_CACHE_DIRECT_IO={spec['mode']}"]
    if spec.get("smoke"): env += ["CUDA_VISIBLE_DEVICES="]
    cmd = ["systemd-run", "--user", "--scope", "--collect", "--quiet", "--slice=saint-xover.slice",
           "-p", f"MemoryMax={int(spec['limit'] * 2**30)}", "-p", "MemorySwapMax=0", f"--unit={unit}"] + env + server_argv(model, spec.get("smoke"))
    res["argv"] = cmd
    ds0 = diskstats(); res["meminfo_before"] = {k: meminfo()[k] for k in ("MemAvailable", "SwapFree", "Cached")}; res["temps_before"] = temps()
    logf = open(f"{rdir}/server.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    res["pid"] = proc.pid; stop_ev = threading.Event(); abort_reason = []
    samples = open(f"{rdir}/telemetry.jsonl", "w")
    def sampler():
        k = 0; d = cg_dir(unit)
        while not stop_ev.is_set():
            s = {"t": now()}
            try:
                s["mem_current"] = int(rd(f"{d}/memory.current", "0") or 0); s["swap_current"] = int(rd(f"{d}/memory.swap.current", "0") or 0)
                s["stat"] = memstat(d); s["events"] = rd(f"{d}/memory.events").split(); s["psi"] = rd(f"{d}/memory.pressure").split("\n")[0]
                io = rd(f"/proc/{proc.pid}/io"); s["io"] = dict((l.split(": ")[0], int(l.split(": ")[1])) for l in io.splitlines() if ": " in l)
                s["disk"] = diskstats(); s["vm_swap"] = (lambda m: m["SwapTotal"] - m["SwapFree"])(meminfo())
                if k % 5 == 0:
                    s["temps"] = temps(); s["gpu"] = gpu()
                    if watch:
                        g = game_running()
                        if g: abort_reason.append(f"GAME {g[:2]}")
                        if sessions_active() or sess_log_lines() != sl0 or qwen4_active(): abort_reason.append("CLIENT SESSION activity or qwen4 started")
                        if abort_reason: proc.send_signal(signal.SIGTERM); stop_ev.set()
            except Exception as e: s["err"] = str(e)
            samples.write(json.dumps(s) + "\n"); samples.flush(); k += 1
            stop_ev.wait(1.0)
    th = threading.Thread(target=sampler, daemon=True); th.start()
    t_launch = now()
    try:
        up = False
        for _ in range(600):
            if proc.poll() is not None: break
            if stop_ev.is_set(): break
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read(); up = True; break
            except Exception: time.sleep(0.5)
        res["load_s"] = now() - t_launch
        if not up: res["why"].append("server did not come up"); raise Abort("noload")
        if spec.get("smoke"): res["prompts"] = build_prompts()
        p1 = open(PROMPT_R1).read(); p2 = open(PROMPT_R2).read()
        for tag, prompt, n in (("r1", p1, spec.get("n1", 64)), ("r2", p2, spec.get("n2", 256))):
            if n <= 0: continue
            t0 = now()
            d = post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1, "seed": 1234, "cache_prompt": False,
                                     "ignore_eos": True, "return_tokens": True}, timeout=900)
            res[tag] = {"wall_s": now() - t0, "timings": d.get("timings"), "tokens_predicted": d.get("tokens_predicted"),
                        "tokens_evaluated": d.get("tokens_evaluated"),
                        "tok_sha": hashlib.sha256(json.dumps(d.get("tokens")).encode()).hexdigest() if d.get("tokens") is not None else None,
                        "text_sha": hashlib.sha256(d.get("content", "").encode()).hexdigest(), "text_head": d.get("content", "")[:120]}
    except Abort: pass
    except Exception as e: res["why"].append(f"request error {e}")
    finally:
        stop_ev.set(); th.join(timeout=10)
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try: proc.wait(60)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(30); res["why"].append("SIGKILL")
        logf.close(); samples.close()
        for _ in range(60):
            if sh(["systemctl", "--user", "is-active", f"{unit}.scope"])[1].strip() != "active": break
            time.sleep(1)
    res["t_end"] = ts(); res["dur_s"] = now() - t_launch; res["disk_delta"] = {k: {kk: diskstats()[k][kk] - v[kk] for kk in v} for k, v in ds0.items()}
    if abort_reason: res["abort"] = abort_reason[0]; res["why"].append("ABORT " + abort_reason[0])
    # telemetry summary
    tel = [json.loads(l) for l in open(f"{rdir}/telemetry.jsonl") if l.strip()]
    res["swap_current_max"] = max([s.get("swap_current", 0) for s in tel] or [0])
    ev = {}
    for s in tel:
        e = s.get("events", [])
        for i in range(0, len(e) - 1, 2):
            try: ev[e[i]] = max(ev.get(e[i], 0), int(e[i + 1]))
            except Exception: pass
    res["mem_events"] = ev; res["mem_peak"] = max([s.get("mem_current", 0) for s in tel] or [0])
    res["anon_peak"] = max([s.get("stat", {}).get("anon", 0) for s in tel] or [0])
    st0 = next((s["stat"] for s in tel if s.get("stat")), {}); st1 = next((s["stat"] for s in reversed(tel) if s.get("stat")), {})
    res["stat_delta"] = {k: st1.get(k, 0) - st0.get(k, 0) for k in ("pgmajfault", "workingset_refault_file", "workingset_activate_file", "pgscan", "pgsteal")}
    io1 = next((s["io"] for s in reversed(tel) if s.get("io")), {}); res["proc_io"] = io1
    res["temps_max"] = {}
    for s in tel:
        for k, v in (s.get("temps") or {}).items(): res["temps_max"][k] = max(res["temps_max"].get(k, 0), v)
    thr = [s["gpu"].get("throttle") for s in tel if isinstance(s.get("gpu"), dict) and s["gpu"].get("throttle")]
    res["gpu_throttle_seen"] = sorted(set(thr))
    # log parsing
    L = rd(f"{rdir}/server.log")
    m = re.search(r"([\d.]+) GiB of mmap'd host experts, ([\d.]+) GiB of memory available, direct I/O (on|off)( \(LLAMA_MOE_CACHE_DIRECT_IO\))?", L)
    if m:
        res["mapped_gib"] = float(m.group(1)); res["avail_gib"] = float(m.group(2)); res["dio_logged"] = m.group(3); res["dio_forced"] = bool(m.group(4))
        res["ratio"] = res["mapped_gib"] / res["avail_gib"] if res["avail_gib"] > 0 else None
        res["auto_decision"] = "on" if (res["avail_gib"] > 0 and res["mapped_gib"] > 1.2 * res["avail_gib"]) else "off"
    res["fallback"] = ("direct I/O read failed" in L) or ("disabled after a failed read" in L)
    res["moe_cache_lines"] = [l[-220:] for l in L.splitlines() if re.search(r"moe_cache|MoE cache|direct I/O|hit rate", l)][-12:]
    # validity
    w = res["why"]
    if spec.get("smoke"):
        res["valid"] = not w and res.get("r1") is not None
        return res
    if not m: w.append("no direct-I/O decision line")
    else:
        want = {"0": ("off", True), "1": ("on", True), "auto": (res["auto_decision"], False)}[spec["mode"]]
        if (res["dio_logged"], res["dio_forced"]) != want: w.append(f"mode mismatch {res['dio_logged']} forced={res['dio_forced']}")
        exp = spec.get("expected_mapped_gib")
        if exp and abs(res["mapped_gib"] - exp) / exp > 0.01: w.append(f"mapped {res['mapped_gib']} != {exp:.2f}")
    if res["fallback"]: w.append("DIRECT_IO_FALLBACK")
    if res["swap_current_max"] > 0: w.append("scope swapped")
    if ev.get("oom_kill", 0) > 0 or ev.get("oom", 0) > 0: w.append("OOM")
    for tag, n in (("r1", spec.get("n1", 64)), ("r2", spec.get("n2", 256))):
        if n > 0 and (res.get(tag) is None or res[tag].get("tokens_predicted") != n): w.append(f"{tag} incomplete")
    res["valid"] = not w
    return res

def plain_model_path():
    return None  # phase C: encrypted root only
    rc, out, _ = sh(["findmnt", "-n", "-o", "TARGET", "-S", "LABEL=cold-storage"])
    t = out.strip().splitlines()
    return f"{t[0]}/{PLAIN_DIRNAME}/Qwen3-30B-A3B-Q6_K.gguf" if t else None

# ---------------- statistics ----------------
def boot_median(xs, n=10000, seed=1):
    rnd = random.Random(seed); m = st.median(xs)
    bs = sorted(st.median([rnd.choice(xs) for _ in xs]) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]
def pct(x): return 100 * (math.exp(x) - 1)

def load_runs():
    if not os.path.exists(RUNS): return []
    return [json.loads(l) for l in open(RUNS) if l.strip()]

def load_decision_runs(s):
    """runs for the bracket / Q3 / tie decision = this session's runs_c.jsonl + earlier archived Phase C sessions listed in
    s["decision_prior_runs"] (paths relative to the project dir). Prior runs get their pair id prefixed with the session label so that
    identical pair names from different sessions (e.g. C-pair-enc-L6-r1 in daytime and g3) are counted as separate pairs, not overwritten."""
    runs = load_runs()
    for ent in s.get("decision_prior_runs", []):
        path = ent["path"] if os.path.isabs(ent["path"]) else f"{P}/{ent['path']}"
        if not os.path.exists(path): continue
        for l in open(path):
            if not l.strip(): continue
            r = json.loads(l); r = dict(r); r["pair"] = f"{ent['session']}:{r.get('pair')}"; r["session"] = ent["session"]
            runs.append(r)
    return runs

def pairs_by_limit(runs, phase_filter=None, model="enc", kind="pair"):
    """returns {limit: [ {d1,d2,dp,ratio..} ]} using valid complete pairs (mmap '0' vs direct '1')."""
    by = {}
    for r in runs:
        if not r.get("valid") or r.get("kind") != kind or r.get("model", "enc") != model: continue
        if phase_filter and r["phase"] not in phase_filter: continue
        by.setdefault(r["pair"], {})[r["slot"]] = r
    out = {}
    for pid, pr in by.items():
        if "A" not in pr or "B" not in pr: continue
        a, b = pr["A"], pr["B"]   # A = mmap (or first of A/A), B = direct (or second of A/A)
        def tps(r, t): return r[t]["timings"]["predicted_per_second"]
        def pms(r): return r["r1"]["timings"]["prompt_ms"]
        out.setdefault(a["limit"], []).append({"pair": pid, "d1": math.log(tps(b, "r1") / tps(a, "r1")), "d2": math.log(tps(b, "r2") / tps(a, "r2")),
            "dp": math.log(pms(a) / pms(b)), "ratio": (a.get("ratio", 0) + b.get("ratio", 0)) / 2,
            "mmap_r1": tps(a, "r1"), "dio_r1": tps(b, "r1"), "mmap_r2": tps(a, "r2"), "dio_r2": tps(b, "r2"),
            "mmap_prompt_s": pms(a) / 1000, "dio_prompt_s": pms(b) / 1000,
            "ident_r1": a["r1"]["tok_sha"] == b["r1"]["tok_sha"], "ident_r2": a["r2"]["tok_sha"] == b["r2"]["tok_sha"]})
    return out

def summarize(pl):
    S = {}
    for L, ps in sorted(pl.items()):
        e = {"n": len(ps), "ratio": st.median([p["ratio"] for p in ps])}
        for k in ("d1", "d2", "dp"):
            m, lo, hi = boot_median([p[k] for p in ps]); e[k] = [m, lo, hi]; e[k + "_pct"] = [pct(m), pct(lo), pct(hi)]
            e[k + "_pos"] = sum(1 for p in ps if p[k] > 0)
        for k in ("mmap_r1", "dio_r1", "mmap_r2", "dio_r2", "mmap_prompt_s", "dio_prompt_s"): e[k] = st.median([p[k] for p in ps])
        e["identical_pairs_r1"] = sum(p["ident_r1"] for p in ps); e["identical_pairs_r2"] = sum(p["ident_r2"] for p in ps)
        S[L] = e
    return S

def crossover(pl, key="d1", nboot=5000):
    """root of median d vs ln(ratio) by linear interpolation between adjacent limits with opposite sign; bootstrap over pairs."""
    def root(table):
        pts = sorted(((math.log(r), d) for r, d in table), key=lambda x: x[0])
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if (y0 <= 0 < y1) or (y0 >= 0 > y1) or (y0 < 0 <= y1):
                if y1 == y0: return math.exp(x0)
                return math.exp(x0 + (0 - y0) * (x1 - x0) / (y1 - y0))
        return None
    base = [(st.median([p["ratio"] for p in ps]), st.median([p[key] for p in ps])) for L, ps in pl.items() if len(ps) >= 2]
    r0 = root(base)
    if r0 is None: return {"r_star": None, "points": base}
    rnd = random.Random(7); bs = []
    for _ in range(nboot):
        tb = []
        for L, ps in pl.items():
            if len(ps) < 2: continue
            s = [rnd.choice(ps) for _ in ps]; tb.append((st.median([p["ratio"] for p in s]), st.median([p[key] for p in s])))
        r = root(tb)
        if r is not None: bs.append(r)
    bs.sort()
    ci = [bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]] if len(bs) > 100 else None
    return {"r_star": r0, "ci95": ci, "boot_found_frac": len(bs) / nboot, "points": base}

# ---------------- state / phase engine ----------------
def load_state():
    if os.path.exists(STATE): return json.load(open(STATE))
    return {"phase": "C", "tasks": [], "notes": [], "L_top": None, "expected_mapped_gib": None, "blocks": [], "consec_invalid": 0, "fallbacks": 0}
def save_state(s):
    tmp = STATE + ".tmp"; json.dump(s, open(tmp, "w"), indent=1); os.replace(tmp, STATE)

def add_pair(s, phase, L, rnd, order, model="enc", kind="pair"):
    pid = f"{phase}-{kind}-{model}-L{L:g}-r{rnd}"
    if any(t["pair"] == pid for t in s["tasks"]): return
    s["tasks"].append({"pair": pid, "phase": phase, "limit": L, "round": rnd, "order": order, "model": model, "kind": kind, "done": False, "runs": {}})
def add_auto(s, phase, L, model="enc"):
    pid = f"{phase}-auto-L{L:g}"
    if any(t["pair"] == pid for t in s["tasks"]): return
    s["tasks"].append({"pair": pid, "phase": phase, "limit": L, "round": 0, "order": "X", "model": model, "kind": "auto", "done": False, "runs": {}})

def init_phase(s):
    if s["phase"] == "C" and not any(t["phase"] == "C" for t in s["tasks"]):
        lims = [L for L, _ in C_PLAN]
        for r in range(1, max(n for _, n in C_PLAN) + 1):
            order = [L for L, n in C_PLAN if r <= n]; random.Random(SEED + 300 + r).shuffle(order)
            for L in order:
                add_pair(s, "C", L, r, "AB" if r % 2 else "BA")
                if r == 1 and L in C_AUTO: add_auto(s, "C", L)

def coarse_limits(s):
    Lt = s["L_top"] or 12.0
    lim = [L for L in (6.0, 8.0, 10.0, 12.0) if L <= Lt]
    if max(lim) < Lt - 0.75: lim.append(Lt)
    return lim

def prior_gpu_s():
    try: return sum(b.get("gpu_s", 0) for b in json.load(open(f"{P}/state.json")).get("blocks", []))
    except Exception: return 4.92 * 3600

def q3_check():
    """(ok, why): the Q3_K_S file may only run if tool/check_gguf_meta.py wrote a marker (sha256 == HF LFS oid, GGUF metadata == official) and the file is unchanged."""
    try: m = json.load(open(Q3_MARKER)); stt = os.stat(MODEL_Q3)
    except Exception as e: return False, f"no verified marker or file missing: {e!r}"
    if not m.get("verified") or m.get("sha256") != Q3_SHA: return False, "marker not verified or sha256 != pinned oid"
    if not all(m.get("checks_ok", {}).values()) or not m.get("checks_ok"): return False, f"marker has failed checks: {[k for k, v in m.get('checks_ok', {}).items() if not v]}"
    if stt.st_size != m["size"] or stt.st_mtime_ns != m["mtime_ns"]: return False, "file size/mtime changed since verification"
    try:
        if expert_bytes(MODEL_Q3) != m["expert_bytes"]: return False, "expert bytes differ from marker"
    except Exception as e: return False, f"header unreadable: {e!r}"
    return True, ""

def q3_open_decision(runs):
    """decision from the Q4_K_M decode D1 CIs (phases C + TR). Returns (decision, text, tie_limits).
    decision: 'q3'  = run Q3 (all points decisive direct wins, OR the only tie is at the lowest Q4_K_M point reached and every point above it is a decisive win)
              'rerun' = a tie anywhere else (skip Q3; re-run the ambiguous point(s) with doubled reps, then re-evaluate)
              'done' = closed (direct loses, CI upper < 0, at some point) or no basis."""
    pl = {L: ps for L, ps in pairs_by_limit(runs, Q4_PHASES).items() if len(ps) >= 3}
    if not pl: return "done", "no Q4_K_M point with >= 3 valid pairs: Q3 skipped (no basis)", []
    S = summarize(pl); rows = sorted(S.items(), key=lambda kv: kv[1]["ratio"])   # ascending ratio: rows[0] = lowest Q4_K_M point reached
    cls = {}
    for L, e in rows:
        lo, hi = e["d1"][1], e["d1"][2]
        cls[L] = "win" if lo > 0 else ("loss" if hi < 0 else "tie")
    desc = "; ".join(f"L={L:g} ratio {e['ratio']:.2f}x n={e['n']} D1 {e['d1_pct'][0]:+.1f}% [{e['d1_pct'][1]:+.1f},{e['d1_pct'][2]:+.1f}] {cls[L]}" for L, e in rows)
    low_L = rows[0][0]; low = rows[0][1]["ratio"]
    if any(c == "loss" for c in cls.values()):
        return "done", f"CLOSED: direct loses (CI < 0) at a Q4_K_M point -> sign change reached; Q3 skipped. {desc}", []
    ties = [L for L in cls if cls[L] == "tie"]
    if not ties:
        return "q3", f"OPEN: direct wins at every Q4_K_M point down to {low:.2f}x. {desc}", []
    if ties == [low_L] and all(cls[L] == "win" for L, _ in rows[1:]):
        return "q3", f"TIE AT LOWEST POINT ONLY (L={low_L:g}, {low:.2f}x) with decisive wins above -> run Q3 anyway: mmap wins at 1.41x-1.60x would close the crossover from both sides. {desc}", ties
    return "rerun", f"TIE ELSEWHERE (ambiguous L={[f'{L:g}' for L in ties]}, lowest point L={low_L:g}): Q3 skipped; re-run the ambiguous point(s) with doubled reps if window and cap allow. {desc}", ties

def pending_tasks(s, phases):
    return [t for t in s["tasks"] if t["phase"] in phases and not t["done"]]

def task_est_s(tasks):
    return sum(120 if t["kind"] == "auto" else PAIR_EST_S for t in tasks)

def budget_left(s, t_b, scope):
    """(window_left_s, cap_left_s). window: until 15 min before --end. cap: Phase C (<=3 h) for C/AA/TR, whole-experiment cap for Q3."""
    used = sum(bb.get("gpu_s", 0) for bb in s["blocks"][:-1]) + (now() - t_b)
    # totalcap fix: the Phase C cap (4.1 h, "inside the 9-hour total") is also bounded by what the 9 h whole-experiment cap
    # leaves after Phase A/B (prior_gpu_s(): sum of state.json blocks = 17717.5 s = 4.922 h; fallback constant 4.92 h)
    cap = min(PHASE_C_CAP_S, GPU_CAP_TOTAL_S - prior_gpu_s()) if scope == "c" else GPU_CAP_TOTAL_S - prior_gpu_s()
    win = (s["window_end"] - WINDOW_END_MARGIN_S - now()) if s.get("window_end") else 8 * 3600
    return win, cap - used

def try_arm_q3(s):
    ok, why = q3_check()
    if not ok:
        s["phase"] = "DONE"; s["q3_decision"]["refused"] = why
        s["notes"].append(f"{ts()} Q3 REFUSED TO RUN (the Q3_K_S file is not verified): {why}"); log("Q3 refused:", why); return
    s["expected_mapped_q3_gib"] = expert_bytes(MODEL_Q3) / 2**30
    for r in range(1, max(n for _, n in Q3_PLAN) + 1):
        order = [L for L, n in Q3_PLAN if r <= n]; random.Random(SEED + 400 + r).shuffle(order)
        for L in order:
            add_pair(s, "Q3", L, r, "AB" if r % 2 else "BA", model="q3ks")
            if r == 1 and L in Q3_AUTO: add_auto(s, "Q3", L, model="q3ks")
    s["phase"] = "Q3"; s["notes"].append(f"{ts()} Q3_K_S (THIRD QUANT, unsloth) phase armed: expected mapped experts {s['expected_mapped_q3_gib']:.3f} GiB (Q3 is sacrificed first if pauses/window/cap get tight)")

def add_tie_reruns(s, ties):
    """doubled reps: add as many extra pairs at each ambiguous limit as that limit's ORIGINAL round count (total planned = 2x original). Same pairing (AB/BA alternating), same gates."""
    orig = dict(C_PLAN)
    for L in sorted(ties):
        n_orig = orig.get(L, 6)
        existing = [t for t in s["tasks"] if t["limit"] == L and t["kind"] == "pair" and t["model"] == "enc" and t["phase"] in Q4_PHASES]
        max_r = max((t["round"] for t in existing), default=0)
        for i in range(1, n_orig + 1):
            rnd = max_r + i
            add_pair(s, "TR", L, rnd, "AB" if rnd % 2 else "BA")

def decide_after_q4(s, runs):
    dec, txt, ties = q3_open_decision(runs)
    s["q3_decision"] = {"decision": dec, "open": dec == "q3", "text": txt, "ties": ties, "t": ts(), "after_rerun": bool(s.get("tie_rerun_rounds", 0))}
    s.setdefault("decisions", []).append(s["q3_decision"])
    s["notes"].append(f"{ts()} Q3 decision: {txt}"); log("Q3 decision:", txt)
    if dec == "q3" and Q3_HOLD:
        s["phase"] = "DONE"; s["q3_decision"]["held"] = "Q3 held for the operator's total-cap decision (cond. 4)"
        s["notes"].append(f"{ts()} Q3 held for the operator's total-cap decision (cond. 4): decision was '{dec}', Q3 not armed, ending with DONE + restore")
        log("Q3 held for the operator's total-cap decision (cond. 4)"); return
    if dec == "q3": try_arm_q3(s); return
    if dec == "rerun":
        if s.get("tie_rerun_rounds", 0) >= 1:
            s["phase"] = "DONE"; s["notes"].append(f"{ts()} tie persists after the doubled-rep re-run -> Q3 skipped, ending the night (DONE + restore); resolve with more data at that ratio in a later approved session"); return
        need = sum(dict(C_PLAN).get(L, 6) for L in ties) * PAIR_EST_S
        win, cap = budget_left(s, s.get("_t_b", now()), "c")
        if win >= need + BUDGET_MARGIN_S and cap >= need + BUDGET_MARGIN_S:
            add_tie_reruns(s, ties); s["tie_rerun_rounds"] = 1; s["phase"] = "TR"
            s["notes"].append(f"{ts()} TR: doubled-rep re-run scheduled at L={[f'{L:g}' for L in ties]} (+{sum(dict(C_PLAN).get(L, 6) for L in ties)} pairs, est {need / 60:.0f} min; window left {win / 60:.0f} min, Phase C cap left {cap / 60:.0f} min)")
        else:
            s["phase"] = "DONE"; s["notes"].append(f"{ts()} TR: doubled-rep re-run NOT scheduled (needs {need / 60:.0f} min, window left {win / 60:.0f} min, Phase C cap left {cap / 60:.0f} min) -> Q3 skipped, ending the night")
        return
    s["phase"] = "DONE"; s["notes"].append(f"{ts()} Q3_K_S arm skipped; ending the night (DONE + restore)")

def evaluate_and_advance(s, runs):
    """C -> AA -> (decision) -> TR (optional doubled-rep tie re-run) -> (decision) -> Q3 (conditional) -> DONE."""
    ph = s["phase"]
    if ph == "C":
        pl = pairs_by_limit(runs, ("C",)); S = summarize(pl) if pl else {}
        cx = crossover(pl, "d1") if pl else {"r_star": None}; s["coarse_crossover"] = cx
        s["notes"].append(f"{ts()} phase C coarse done: points {sorted(pl)}; crossover_d1 r*={cx.get('r_star')}; dropped={[t['pair'] for t in s['tasks'] if t.get('dropped')]}")
        for r in range(1, AA_ROUNDS + 1): add_pair(s, "AA", AA_L, r, "AB", kind="aa")
        s["phase"] = "AA"
    elif ph in ("AA", "TR"):
        decide_after_q4(s, runs)
    elif ph == "Q3":
        s["phase"] = "DONE"

def next_task(s):
    for t in s["tasks"]:
        if t["phase"] == s["phase"] and not t["done"]: return t
    return None

def runs_of_task(t):
    if t["kind"] == "auto": return [("X", "auto")]
    if t["kind"] == "aa": return [("A", "0"), ("B", "0")] if t["order"] == "AB" else [("B", "0"), ("A", "0")]
    return [("A", "0"), ("B", "1")] if t["order"] == "AB" else [("B", "1"), ("A", "0")]

# ---------------- analysis / status ----------------
def _ols(pts):
    if len(pts) < 3: return None
    xs = [math.log(r) for r, d in pts]; ys = [d for r, d in pts]; n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0: return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx; a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys); ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    return {"a": a, "b": b, "r2": 1 - ss_res / ss_tot if ss_tot else 1.0, "n": n, "zero_ratio": math.exp(-a / b) if b > 0 else None}

def combined_table(S4, S3):
    """Q6_K (Phase A/B in runs.jsonl, encrypted root) + Q4_K_M (Phase C) + Q3_K_S (if run): benefit vs logged ratio, with per-quant and pooled fits."""
    old = [json.loads(l) for l in open(OLD_RUNS) if l.strip()] if os.path.exists(OLD_RUNS) else []
    S6 = summarize(pairs_by_limit(old, ("F", "A", "R", "B"), model="enc")) if old else {}
    rows = []
    for quant, src_, S in (("Q6_K", "official Qwen, Phase A/B (ngxson's quant)", S6), ("Q4_K_M", QUANT["enc"][1], S4), ("Q3_K_S", "unsloth THIRD-PARTY", S3)):
        for L, e in S.items():
            rows.append({"quant": quant, "source": src_, "limit": L, "ratio": e["ratio"], "n": e["n"], "d1": e["d1"][0], "d1_pct": e["d1_pct"], "d2_pct": e["d2_pct"], "dp_pct": e["dp_pct"], "mmap_r1": e["mmap_r1"], "dio_r1": e["dio_r1"]})
    rows.sort(key=lambda r: r["ratio"])
    fits = {q: _ols([(r["ratio"], r["d1"]) for r in rows if r["quant"] == q]) for q in ("Q6_K", "Q4_K_M", "Q3_K_S")}
    fits["pooled (all quants run)"] = _ols([(r["ratio"], r["d1"]) for r in rows])
    ov = []
    for i, a_ in enumerate(rows):
        for b_ in rows[i + 1:]:
            if a_["quant"] != b_["quant"] and abs(math.log(a_["ratio"] / b_["ratio"])) < 0.03:
                ov.append(f"{a_['quant']} {a_['ratio']:.2f}x D1 {a_['d1_pct'][0]:+.1f}% [{a_['d1_pct'][1]:+.1f},{a_['d1_pct'][2]:+.1f}] vs {b_['quant']} {b_['ratio']:.2f}x {b_['d1_pct'][0]:+.1f}% [{b_['d1_pct'][1]:+.1f},{b_['d1_pct'][2]:+.1f}]")
    return {"rows": rows, "fits": fits, "same_ratio_overlaps": ov, "note": "ratio is the right predictor if the quants fall on one curve (overlapping CIs at equal ratio, similar per-quant fits)"}

def analyze(s=None):
    s = s or load_state(); runs = load_runs(); os.makedirs(f"{P}/analysis", exist_ok=True)
    out = {"t": ts(), "phase": s["phase"], "sha_pin": SHA_PIN, "L_top": s.get("L_top"), "expected_mapped_gib": s.get("expected_mapped_gib"),
           "runs_total": len(runs), "runs_valid": sum(1 for r in runs if r.get("valid")), "notes": s.get("notes", []), "blocks": s.get("blocks", [])}
    pl = pairs_by_limit(runs, Q4_PHASES); out["enc_by_limit"] = summarize(pl)
    out["crossover_d1"] = crossover(pl, "d1") if pl else None; out["crossover_d2"] = crossover(pl, "d2") if pl else None
    out["plain_by_limit"] = summarize(pairs_by_limit(runs, ("B",), model="plain"))
    aa = pairs_by_limit(runs, ("AA",), kind="aa"); out["aa"] = summarize(aa)
    out["auto"] = [{"limit": r["limit"], "ratio": r.get("ratio"), "auto_decision_computed": r.get("auto_decision"), "auto_logged": r.get("dio_logged"),
                    "r1_tps": (r.get("r1") or {}).get("timings", {}).get("predicted_per_second")} for r in runs if r.get("kind") == "auto"]
    out["auto_decision_by_limit"] = {}
    for r in runs:
        if r.get("ratio"): out["auto_decision_by_limit"].setdefault(f'{r.get("quant", "Q4_K_M")} {r["limit"]}', set()).add((round(r["ratio"], 3), r["auto_decision"]))
    out["auto_decision_by_limit"] = {k: sorted(v) for k, v in out["auto_decision_by_limit"].items()}
    ref = {}
    for r in runs:
        if r.get("valid") and r.get("model", "enc") == "enc" and r.get("r1"): ref.setdefault("r1", {}).setdefault(r["r1"]["tok_sha"], 0); ref["r1"][r["r1"]["tok_sha"]] += 1
        if r.get("valid") and r.get("model", "enc") == "enc" and r.get("r2"): ref.setdefault("r2", {}).setdefault(r["r2"]["tok_sha"], 0); ref["r2"][r["r2"]["tok_sha"]] += 1
    out["identity_distinct_outputs"] = {k: sorted(v.values(), reverse=True) for k, v in ref.items()}
    out["invalid"] = [{"id": r["id"], "why": r["why"]} for r in runs if not r.get("valid")][-20:]
    q3pl = pairs_by_limit(runs, ("Q3",), model="q3ks"); out["q3_by_limit"] = summarize(q3pl)
    out["q3_crossover_d1"] = crossover(q3pl, "d1") if q3pl else None; out["q3_decision"] = s.get("q3_decision")
    out["quant_labels"] = {"Q6_K": "official Qwen/Qwen3-30B-A3B-GGUF, Phase A/B (same model+quant as ngxson's test)", "Q4_K_M": QUANT["enc"][1], "Q3_K_S": QUANT["q3ks"][1]}
    out["combined_benefit_vs_ratio"] = combined_table(out["enc_by_limit"], out["q3_by_limit"])
    json.dump(out, open(f"{P}/analysis/summary_c.json", "w"), indent=1, default=str)
    md = [f"# Saint direct-I/O crossover: status ({out['t']} MST)", "", f"- phase: **{s['phase']}**   build {SHA_PIN[:9]}   driver pid: {rd(LOCK).strip() or '-'}",
          f"- runs: {out['runs_valid']} valid / {out['runs_total']} total   L_top={s.get('L_top')}   expected mapped experts {s.get('expected_mapped_gib')} GiB",
          f"- HALT file: {'YES - ' + rd(HALT).strip() if os.path.exists(HALT) else 'no'}", "", "## Notes"] + [f"- {n}" for n in out["notes"]]
    md += ["", "## Q4_K_M (official Qwen) by limit, encrypted LUKS/btrfs: positive % = direct I/O faster", "| limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % | prompt % | mmap/direct D1 t/s | mmap/direct prompt s | identical r1/r2 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for L, e in out["enc_by_limit"].items():
        md.append(f"| {L:g} | {e['ratio']:.2f} | {e['n']} | {e['d1_pct'][0]:+.1f} [{e['d1_pct'][1]:+.1f}, {e['d1_pct'][2]:+.1f}] | {e['d1_pos']}/{e['n']} | {e['d2_pct'][0]:+.1f} [{e['d2_pct'][1]:+.1f}, {e['d2_pct'][2]:+.1f}] | {e['dp_pct'][0]:+.1f} | {e['mmap_r1']:.2f}/{e['dio_r1']:.2f} | {e['mmap_prompt_s']:.1f}/{e['dio_prompt_s']:.1f} | {e['identical_pairs_r1']}/{e['identical_pairs_r2']} of {e['n']} |")
    for name in ("crossover_d1", "crossover_d2"):
        c = out[name]; md.append(f"- {name}: r* = {c and c.get('r_star')}, CI95 {c and c.get('ci95')}")
    if out.get("q3_decision"): md += ["", f"## Q3 decision ({out['q3_decision'].get('t')}): {out['q3_decision'].get('text')}"] + ([f"- REFUSED: {out['q3_decision']['refused']}"] if out["q3_decision"].get("refused") else [])
    if out["q3_by_limit"]:
        md += ["", "## Q3_K_S arm: THIRD QUANT, unsloth/Qwen3-30B-A3B-GGUF (not the official Qwen file; imatrix quant), by limit", "| limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % | prompt % | mmap/direct D1 t/s |", "|---|---|---|---|---|---|---|---|"]
        for L, e in out["q3_by_limit"].items():
            md.append(f"| {L:g} | {e['ratio']:.2f} | {e['n']} | {e['d1_pct'][0]:+.1f} [{e['d1_pct'][1]:+.1f}, {e['d1_pct'][2]:+.1f}] | {e['d1_pos']}/{e['n']} | {e['d2_pct'][0]:+.1f} | {e['dp_pct'][0]:+.1f} | {e['mmap_r1']:.2f}/{e['dio_r1']:.2f} |")
    cb = out["combined_benefit_vs_ratio"]
    md += ["", "## Combined benefit-vs-ratio (decode D1, direct vs mmap; + = direct faster), sorted by logged ratio", "| quant | source | ratio | L GiB | n | D1 % [95% CI] | D2 % | prompt % | mmap/direct D1 t/s |", "|---|---|---|---|---|---|---|---|---|"]
    for r in cb["rows"]: md.append(f"| {r['quant']} | {r['source']} | {r['ratio']:.2f} | {r['limit']:g} | {r['n']} | {r['d1_pct'][0]:+.1f} [{r['d1_pct'][1]:+.1f}, {r['d1_pct'][2]:+.1f}] | {r['d2_pct'][0]:+.1f} | {r['dp_pct'][0]:+.1f} | {r['mmap_r1']:.2f}/{r['dio_r1']:.2f} |")
    for k, v in cb["fits"].items(): md.append(f"- fit {k}: " + (f"D1 = {v['a']:+.3f} + {v['b']:.3f} ln(ratio), R2 {v['r2']:.3f}, n_points {v['n']}" + (f", zero at {v['zero_ratio']:.2f}x (extrapolation only)" if v.get("zero_ratio") else "") if v else "n/a"))
    for o in cb["same_ratio_overlaps"]: md.append(f"- same-ratio overlap: {o}")
    if out["plain_by_limit"]:
        md += ["", "## Plain (cold-storage ext4) by limit", "| limit | ratio | n | D1 % [CI] | D2 % | prompt % |", "|---|---|---|---|---|---|"]
        for L, e in out["plain_by_limit"].items():
            md.append(f"| {L:g} | {e['ratio']:.2f} | {e['n']} | {e['d1_pct'][0]:+.1f} [{e['d1_pct'][1]:+.1f}, {e['d1_pct'][2]:+.1f}] | {e['d2_pct'][0]:+.1f} | {e['dp_pct'][0]:+.1f} |")
    if out["aa"]:
        for L, e in out["aa"].items(): md.append(f"- A/A noise floor at {L:g} GiB: D1 {e['d1_pct'][0]:+.1f}% [{e['d1_pct'][1]:+.1f}, {e['d1_pct'][2]:+.1f}] n={e['n']}")
    md += ["", "## Auto-heuristic decision (amendment 2): every run logs mapped/avail; auto = mapped > 1.2 x avail"]
    for k, v in out["auto_decision_by_limit"].items(): md.append(f"- {k} GiB: " + ", ".join(f"{r}x->{d}" for r, d in v[:4]))
    for a in out["auto"]: md.append(f"- auto-arm run L={a['limit']}: logged {a['auto_logged']}, computed {a['auto_decision_computed']}, ratio {a['ratio']}, R1 {a['r1_tps']} t/s")
    md += ["", "## Production restores"] + [f"- {b.get('start')} -> {b.get('end')}: runs {b.get('runs')}, restore ok={b.get('restore_ok')} md5={b.get('restore', {}).get('md5')} mean_len={b.get('restore', {}).get('draft_mean_len')} {b.get('end_reason','')}" for b in s.get("blocks", [])]
    md += ["", "## Last invalid runs"] + [f"- {i['id']}: {i['why']}" for i in out["invalid"][-8:]]
    md += ["", f"Driver log: {DLOG}   Raw runs: {RUNS}   Per-run dirs: {P}/runs/"]
    open(STATUS_MD, "w").write("\n".join(md) + "\n")
    return out

# ---------------- driver ----------------
def block_preflight():
    g = game_running()
    if g: return f"game running: {g[:2]}"
    if sessions_active(): return f"llm-swap session active: {sessions_active()}"
    if prod_clients(): return "open client connection to qwen4"
    if unit_md5() != PROD_MD5: return f"production unit md5 changed: {unit_md5()}"
    if os.path.exists(HALT): return "HALT file present"
    if os.path.exists(STOPFILE): return "STOP file present"
    return None

def maybe_copy_plain(s):
    """phase B prep: copy the verified model to <cold-storage>/saint-direct-io if the operator has mounted the drive. Writes only that one directory."""
    pm = plain_model_path()
    if not pm: return "cold-storage not mounted"
    d = os.path.dirname(pm)
    if os.path.exists(pm + ".verified"): return "ok"
    mnt = os.path.dirname(d)
    if not os.path.isdir(d):
        if not os.access(mnt, os.W_OK): return f"{mnt} not writable by the current user; the operator needs to create {d} owned by that user"
        os.mkdir(d)
    rc, out, _ = sh(f"df -B1 --output=avail {d} | tail -1")
    if int(out.strip()) < 30 * 10**9 and not os.path.exists(pm + ".part") and not os.path.exists(pm): return "less than 30 GB free on cold-storage"
    log("phase B prep: copying model to", pm)
    rc, _, err = sh(["nice", "-n", "19", "ionice", "-c3", "cp", "--no-clobber", MODEL_ENC, pm + ".part"], timeout=7200)
    if rc != 0: return f"copy failed {err[:200]}"
    rc, out, _ = sh(["nice", "-n", "19", "ionice", "-c3", "sha256sum", pm + ".part"], timeout=3600)
    if out.split()[0] != MODEL_SHA: return "copy sha mismatch"
    os.rename(pm + ".part", pm); open(pm + ".verified", "w").write(MODEL_SHA + "\n"); evict(pm)
    return "ok"

def drive(start_iso, end_iso):
    lf = open(LOCK, "a+")
    try: fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: print("another driver holds the lock; not starting"); sys.exit(2)
    lf.seek(0); lf.truncate(); lf.write(str(os.getpid())); lf.flush()
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(SystemExit("SIGTERM")))
    t_start = dt.datetime.fromisoformat(start_iso).timestamp(); t_end = dt.datetime.fromisoformat(end_iso).timestamp()
    s = load_state(); s["window_end"] = t_end
    if not s.get("expected_mapped_gib"): s["expected_mapped_gib"] = expert_bytes(MODEL_ENC) / 2**30
    init_phase(s); save_state(s); analyze(s)
    log("Q3_K_S arm file check (informational at start):", q3_check())
    log(f"driver pid {os.getpid()} armed: window {ts(t_start)} -> {ts(t_end)}, phase {s['phase']}")
    while True:
        if now() < t_start:
            time.sleep(min(300, t_start - now())); continue
        if now() >= t_end - 15 * 60: log("window closing; driver exits"); break
        if s["phase"] in ("DONE", "FAILFAST_NOT_REPRODUCED", "STOPPED"):
            log("phase", s["phase"], "- nothing more to run")
            if s["phase"] == "DONE" and plain_model_path() and not s.get("unmount_tried"):
                rc, out, err = sh(["udisksctl", "unmount", "-b", "/dev/disk/by-label/cold-storage", "--no-user-interaction"])
                s["unmount_tried"] = True; s["notes"].append(f"{ts()} cold-storage unmount rc={rc} {(out + err).strip()[:160]}"); save_state(s); analyze(s)
            break
        if s["phase"] == "B":
            msg = maybe_copy_plain(s)
            if msg != "ok":
                if not s.get("phaseB_wait_noted"): s["notes"].append(f"{ts()} phase B waiting: {msg}"); s["phaseB_wait_noted"] = True; save_state(s); analyze(s)
                log("phase B not runnable:", msg, "- rechecking in 10 min (phase A results stand)"); time.sleep(600); continue
        why = block_preflight()
        if why:
            log("block preflight failed:", why)
            if "HALT" in why or "md5" in why or "STOP" in why: break
            time.sleep(600); continue
        # ---- block ----
        b = {"start": ts(), "runs": 0}; s["blocks"].append(b); s["_t_b"] = now(); save_state(s)
        was_active = qwen4_active(); b["prod_was_active"] = was_active; sl0 = sess_log_lines(); t_b = now(); stop_night = None
        try:
            if was_active:
                log("stopping qwen4.service for the block"); sh(["systemctl", "--user", "stop", "qwen4.service"], timeout=90)
            for _ in range(60):
                g = gpu()
                if g.get("mem_mib", 99999) < 3000: break
                time.sleep(1)
            b["gpu_mem_after_stop"] = gpu().get("mem_mib")
            if b["gpu_mem_after_stop"] is None or b["gpu_mem_after_stop"] > 4500: raise Abort(f"GPU memory not free ({b['gpu_mem_after_stop']} MiB)")
            if s.get("L_top") is None:
                ma = meminfo()["MemAvailable"] / 2**30; s["mem_available_at_first_block_gib"] = ma
                s["L_top"] = math.floor((ma - MEM_MARGIN_GIB) * 2) / 2; s["notes"].append(f"{ts()} MemAvailable {ma:.2f} GiB with production stopped -> largest allowed L {s['L_top']} (rule L <= MemAvailable - {MEM_MARGIN_GIB})")
                save_state(s)
            max_run = 240
            while True:
                if now() - t_b > BLOCK_MAX_S - max_run - 60: b["end_reason"] = "block time"; break
                if now() >= t_end - 15 * 60: b["end_reason"] = "window end"; break
                if os.path.exists(STOPFILE): stop_night = "STOP file"; break
                t = next_task(s)
                if t is None:
                    ph_before = s["phase"]; ntask_before = len(s["tasks"])
                    evaluate_and_advance(s, load_decision_runs(s)); save_state(s); analyze(s)
                    if s["phase"] == ph_before and len(s["tasks"]) == ntask_before:
                        s["phase"] = "STOPPED"; s["notes"].append(f"{ts()} phase {ph_before}: no new tasks after evaluation -> stopped"); save_state(s)
                        stop_night = "no runnable tasks"; break
                    if s["phase"] in ("DONE", "FAILFAST_NOT_REPRODUCED"): b["end_reason"] = s["phase"]; break
                    if s["phase"] == "B" and not (plain_model_path() and os.path.exists(plain_model_path() + ".verified")):
                        b["end_reason"] = "phase B needs the cold-storage copy (done outside blocks)"; break
                    if next_task(s) is None and s["phase"] == ph_before:
                        s["phase"] = "STOPPED"; s["notes"].append(f"{ts()} phase {ph_before} produced no runnable tasks (too many invalid runs) -> stopped"); save_state(s)
                        stop_night = "no runnable tasks"; break
                    continue
                used_s = sum(bb.get("gpu_s", 0) for bb in s["blocks"][:-1]) + (now() - t_b)
                cap_s = min(PHASE_C_CAP_S, GPU_CAP_TOTAL_S - prior_gpu_s()) if s["phase"] in ("C", "AA", "TR") else GPU_CAP_TOTAL_S - prior_gpu_s()  # totalcap fix: never exceed the 9 h total
                if used_s + max_run > cap_s: stop_night = f"GPU cap reached (phase {s['phase']}: used {used_s / 3600:.2f} h of {cap_s / 3600:.2f} h; whole-experiment cap {GPU_CAP_TOTAL_S / 3600:.1f} h)"; break
                if True:  # memory-floor gate applies to every task
                    ok_mem = False
                    for _try in range(6):
                        ma = meminfo()["MemAvailable"] / 2**30
                        if ma >= t["limit"] + MEM_MARGIN_GIB: ok_mem = True; break
                        log(f"memory-floor gate: MemAvailable {ma:.2f} < L {t['limit']:g} + {MEM_MARGIN_GIB}; wait 60 s ({_try + 1}/6)"); time.sleep(60)
                    if not ok_mem:
                        t["done"] = True; t["dropped"] = f"memfloor: MemAvailable {ma:.2f} GiB < L {t['limit']:g} + {MEM_MARGIN_GIB}"
                        s["notes"].append(f"{ts()} DROPPED {t['pair']}: {t['dropped']}"); save_state(s); analyze(s); continue
                tc = temps()
                if max([v for k, v in tc.items() if k.startswith("nvme")] or [0]) >= 70 or tc.get("cpu", 0) >= 85:
                    log("hot, pausing 10 min", tc); time.sleep(600); tc = temps()
                    if max([v for k, v in tc.items() if k.startswith("nvme")] or [0]) >= 75: stop_night = f"thermal {tc}"; break
                if s["phase"] == "Q3":
                    pend = pending_tasks(s, Q4_PHASES + ("AA",)); need = task_est_s(pend)
                    this = 120 if t["kind"] == "auto" else PAIR_EST_S
                    win, cap = budget_left(s, t_b, "all")
                    _, cap_c = budget_left(s, t_b, "c")
                    if pend: cap = min(cap, cap_c)
                    if pend or win < need + this + BUDGET_MARGIN_S or cap < need + this + BUDGET_MARGIN_S:
                        for q in pending_tasks(s, ("Q3",)):
                            q["done"] = True; q["dropped"] = "Q3 yielded: window/cap/priority reserve"
                        s["notes"].append(f"{ts()} Q3 YIELDED (Q3 time is sacrificed first; Q4_K_M points and tie re-runs have priority): pending priority tasks {len(pend)}, window left {win / 60:.0f} min, cap left {cap / 60:.0f} min, need for this Q3 task {this / 60:.0f} min + reserve {need / 60:.0f} min")
                        if pend:   # a Q4_K_M / tie-rerun task is still pending: run it (priority), then re-evaluate
                            s["q3_yield_resume"] = pend[0]["phase"]; s["phase"] = pend[0]["phase"]
                            s["notes"].append(f"{ts()} Q3 dropped; resuming pending priority phase {s['phase']}")
                        log("Q3 yielded:", s["notes"][-1]); save_state(s); analyze(s); continue
                if game_running(): stop_night = "GAME"; break
                if sessions_active() or sess_log_lines() != sl0 or qwen4_active(): stop_night = "Client session activity"; break
                if t["model"] == "q3ks":
                    ok_q3, why_q3 = q3_check()
                    if not ok_q3: log("Q3 refused:", why_q3); raise Abort(f"Q3_K_S not verified: {why_q3}")
                for slot, mode in runs_of_task(t):
                    if t["runs"].get(slot, {}).get("valid"): continue
                    att = t["runs"].get(slot, {}).get("attempts", 0)
                    if att >= 2: continue
                    spec = {"id": f"{t['pair']}-{slot}-a{att + 1}" + (f"-g{s['gen']}" if s.get("gen", 1) > 1 else "") + (f"-res{s['resume_n']}" if s.get("resume_n") else ""), "pair": t["pair"], "slot": slot, "phase": t["phase"], "limit": t["limit"], "mode": mode,
                            "model": t["model"], "kind": t["kind"], "round": t["round"], "n1": 64, "n2": 256,
                            "expected_mapped_gib": s.get("expected_mapped_q3_gib") if t["model"] == "q3ks" else s.get("expected_mapped_gib"),
                            "quant": QUANT[t["model"]][0], "source_repo": QUANT[t["model"]][1]}
                    log("run", spec["id"], f"L={spec['limit']} mode={mode} model={spec['model']}")
                    time.sleep(20)
                    r = run_one(spec, sl0)
                    with open(RUNS, "a") as f: f.write(json.dumps(r, default=str) + "\n")
                    b["runs"] += 1; max_run = max(max_run, int(r.get("dur_s", 0)) + 60)
                    t["runs"][slot] = {"attempts": att + 1, "valid": r["valid"], "id": spec["id"]}
                    log("  ->", "valid" if r["valid"] else f"INVALID {r['why']}", f"ratio={r.get('ratio')} r1={((r.get('r1') or {}).get('timings') or {}).get('predicted_per_second')} r2={((r.get('r2') or {}).get('timings') or {}).get('predicted_per_second')} dur={r.get('dur_s', 0):.0f}s")
                    if r.get("abort"): stop_night = r["abort"]; break
                    s["consec_invalid"] = 0 if r["valid"] else s["consec_invalid"] + 1
                    if r.get("fallback"): s["fallbacks"] += 1
                    if r.get("mem_events", {}).get("oom_kill", 0) > 0: stop_night = "OOM kill in scope"
                    if s["consec_invalid"] >= 3: stop_night = "3 consecutive invalid runs"
                    if s["fallbacks"] >= 3: stop_night = "3 direct-I/O fallbacks"
                    save_state(s)
                    if stop_night: break
                if stop_night: break
                if all(t["runs"].get(sl, {}).get("valid") or t["runs"].get(sl, {}).get("attempts", 0) >= 2 for sl, _ in runs_of_task(t)):
                    t["done"] = True; save_state(s); analyze(s)
        except Abort as e: stop_night = f"abort: {e}"
        except SystemExit as e: stop_night = f"driver terminated: {e}"
        except Exception as e: stop_night = f"driver error: {e!r}"
        finally:
            b["gpu_s"] = now() - t_b
            ok, rep = prod_verify(restore_running=was_active)
            b["restore_ok"] = ok; b["restore"] = rep; b["end"] = ts()
            if stop_night: b["end_reason"] = stop_night
            log("block end:", b.get("end_reason"), "restore ok" if ok else f"RESTORE FAILED {rep}")
            if not ok: open(HALT, "w").write(f"{ts()} production restore verification failed: {json.dumps(rep)}\n")
            save_state(s); analyze(s)
        if not b["restore_ok"] or stop_night:
            if stop_night and stop_night.startswith("driver terminated"): break
            s["notes"].append(f"{ts()} night stopped: {stop_night or 'restore failure'}"); save_state(s); analyze(s); break
        time.sleep(180)
    analyze(s); log("driver exit")

# ---------------- non-GPU helpers ----------------
def microbench(path, tag, nbytes=4 * 2**30):
    """O_DIRECT 8 threads x 2 MiB random reads over the expert region, and single-thread mmap fault reads; both after eviction."""
    allt, data_start = gguf_parse(path)
    tens = [(n, o, nb) for n, t, nb, o in allt if "_exps" in n]
    size = os.path.getsize(path)
    rnd = random.Random(3); chunk = 2 * 2**20
    lo = min(o for _, o, _ in tens) + data_start; hi = size - chunk
    offs = [((lo + rnd.randrange(0, hi - lo)) // chunk) * chunk for _ in range(nbytes // chunk)]
    out = {"tag": tag, "path": path}
    evict(path); out["resident_before_direct"] = residency(path)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT); q = list(offs); lk = threading.Lock(); got = [0]
    def w():
        buf = mmap.mmap(-1, chunk)
        while True:
            with lk:
                if not q: return
                o = q.pop()
            n = os.preadv(fd, [buf], o)
            with lk: got[0] += n
    t0 = time.time(); th = [threading.Thread(target=w) for _ in range(8)]
    [x.start() for x in th]; [x.join() for x in th]; dtm = time.time() - t0; os.close(fd)
    out["direct_GBps"] = got[0] / dtm / 1e9; out["direct_bytes"] = got[0]
    evict(path); out["resident_before_mmap"] = residency(path)
    fd = os.open(path, os.O_RDONLY); mm = mmap.mmap(fd, size, prot=mmap.PROT_READ); s = 0
    t0 = time.time()
    for o in offs[: len(offs) // 4]:
        for p in range(o, o + chunk, PG): s += mm[p]
    dtm = time.time() - t0; out["mmap_fault_GBps_1thread"] = (len(offs) // 4) * chunk / dtm / 1e9
    mm.close(); os.close(fd); evict(path)
    return out

def ntok(text):
    return len(post("/tokenize", {"content": text}, timeout=60)["tokens"])
def fit_prefix(text, target):
    words = text.split(" "); lo, hi = 1, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ntok(" ".join(words[:mid])) <= target: lo = mid
        else: hi = mid - 1
    t = " ".join(words[:lo]); return t, ntok(t)
def build_prompts():
    """fixed prompts from the pinned llama.cpp docs: R1 ~425 tokens (ngxson/am17an used 418-432), R2 ~120 tokens."""
    if os.path.exists(PROMPT_R1 + ".final") and os.path.exists(PROMPT_R2 + ".final"):
        return json.load(open(PROMPT_R1 + ".final"))
    t1, n1 = fit_prefix(open(f"{P}/llama.cpp-src/docs/build.md").read(), 425)
    t2, n2 = fit_prefix(open(f"{P}/llama.cpp-src/docs/speculative.md").read(), 120)
    open(PROMPT_R1, "w").write(t1); open(PROMPT_R2, "w").write(t2)
    info = {"r1_tokens": n1, "r2_tokens": n2, "r1_sha": hashlib.sha256(t1.encode()).hexdigest(), "r2_sha": hashlib.sha256(t2.encode()).hexdigest()}
    json.dump(info, open(PROMPT_R1 + ".final", "w")); open(PROMPT_R2 + ".final", "w").write("see prompt_r1.txt.final\n")
    return info

def smoke():
    """non-GPU: CUDA hidden. Builds the fixed prompts via /tokenize, then one tiny completion through the full run path."""
    os.makedirs(f"{P}/runs", exist_ok=True)
    sl0 = sess_log_lines()
    r1 = f"{P}/tool/prompt_r1.txt"; r2 = f"{P}/tool/prompt_r2.txt"
    if not os.path.exists(r1):
        open(r1, "w").write("Hello"); open(r2, "w").write("Hi")
    spec = {"id": f"smoke-{int(now())}", "pair": "smoke", "slot": "S", "phase": "smoke", "limit": 8.0, "mode": "0", "model": "enc",
            "kind": "smoke", "n1": 4, "n2": 0, "smoke": True}
    res = run_one(spec, sl0, watch=False)
    print(json.dumps({k: res.get(k) for k in ("valid", "why", "load_s", "dur_s", "r1", "swap_current_max", "mem_peak", "anon_peak", "mem_events", "stat_delta", "resident_before", "moe_cache_lines")}, indent=1, default=str))
    return res

def smoke_gpu():
    """ONE real GPU run (forced direct I/O, 8 GiB scope, 8 tokens) through the full validity path; production stopped for it and restored+verified after."""
    why = block_preflight()
    if why: print("PREFLIGHT FAIL:", why); sys.exit(3)
    sl0 = sess_log_lines(); was_active = qwen4_active(); res = None; err = None
    try:
        if was_active: sh(["systemctl", "--user", "stop", "qwen4.service"], timeout=90)
        for _ in range(60):
            if gpu().get("mem_mib", 99999) < 3000: break
            time.sleep(1)
        print("gpu mem after stop:", gpu().get("mem_mib"), "MemAvailable GiB:", round(meminfo()["MemAvailable"] / 2**30, 2))
        spec = {"id": f"smokegpu-{int(now())}", "pair": "smokegpu", "slot": "S", "phase": "smoke", "limit": 8.0, "mode": "1", "model": "enc",
                "kind": "smoke", "n1": 8, "n2": 0, "expected_mapped_gib": expert_bytes(MODEL_ENC) / 2**30}
        res = run_one(spec, sl0)
        with open(RUNS, "a") as f: f.write(json.dumps(res, default=str) + "\n")
    except Exception as e: err = repr(e)
    finally:
        ok, rep_ = prod_verify(restore_running=was_active)
        print("production restore ok:", ok, json.dumps(rep_))
    if res:
        print(json.dumps({k: res.get(k) for k in ("id", "valid", "why", "mapped_gib", "avail_gib", "ratio", "dio_logged", "dio_forced", "auto_decision", "fallback", "swap_current_max", "mem_events", "load_s", "dur_s")}, indent=1, default=str))
        print("moe_cache_lines:"); [print("  ", l) for l in res.get("moe_cache_lines", [])]
        print("r1 timings:", (res.get("r1") or {}).get("timings"))
    if err: print("ERROR", err)
    sys.exit(0 if (res and res["valid"] and ok) else 1)

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__); sys.exit(0)
    if a[0] == "gguf-experts": b = expert_bytes(a[1]); print(b, f"{b / 2**30:.3f} GiB")
    elif a[0] == "microbench": print(json.dumps(microbench(a[1], a[2]), indent=1))
    elif a[0] == "smoke": smoke()
    elif a[0] == "smoke-gpu": smoke_gpu()
    elif a[0] == "analyze": analyze(); print(open(STATUS_MD).read())
    elif a[0] == "drive":
        i = a.index("--start"); j = a.index("--end"); drive(a[i + 1], a[j + 1])
    else: print(__doc__)
