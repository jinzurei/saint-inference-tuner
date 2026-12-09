#!/usr/bin/env python3
"""Saint direct-I/O crossover driver (approved design, two amendments).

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
MODEL_ENC = f"{P}/models/Qwen3-30B-A3B-Q6_K.gguf"
MODEL_SHA = "0c1754eaf4514d9cb6aaf1a6a2c15cd496d56b8413843b2ea9328f215a5eb8ff"
PLAIN_DIRNAME = "saint-direct-io"
PORT = 18290
PROD_UNIT = f"{HOME}/.config/systemd/user/qwen4.service"
PROD_MD5 = "662be2093aeb956e354c9e656b74fe87"
STATE = f"{P}/state.json"; RUNS = f"{P}/runs.jsonl"; STATUS_MD = f"{P}/STATUS.md"; DLOG = f"{P}/logs/driver.log"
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
    model = MODEL_ENC if spec.get("model", "enc") == "enc" else plain_model_path()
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
    return {"phase": "F", "tasks": [], "notes": [], "L_top": None, "expected_mapped_gib": None, "blocks": [], "consec_invalid": 0, "fallbacks": 0}
def save_state(s):
    tmp = STATE + ".tmp"; json.dump(s, open(tmp, "w"), indent=1); os.replace(tmp, STATE)

def add_pair(s, phase, L, rnd, order, model="enc", kind="pair"):
    pid = f"{phase}-{kind}-{model}-L{L:g}-r{rnd}"
    if any(t["pair"] == pid for t in s["tasks"]): return
    s["tasks"].append({"pair": pid, "phase": phase, "limit": L, "round": rnd, "order": order, "model": model, "kind": kind, "done": False, "runs": {}})
def add_auto(s, phase, L):
    pid = f"{phase}-auto-L{L:g}"
    if any(t["pair"] == pid for t in s["tasks"]): return
    s["tasks"].append({"pair": pid, "phase": phase, "limit": L, "round": 0, "order": "X", "model": "enc", "kind": "auto", "done": False, "runs": {}})

def init_phase(s):
    ph = s["phase"]
    if ph == "F" and not any(t["phase"] == "F" for t in s["tasks"]):
        for r in range(1, 5): add_pair(s, "F", 8.0, r, "AB" if r % 2 else "BA")
        add_auto(s, "F", 8.0)

def coarse_limits(s):
    Lt = s["L_top"] or 12.0
    lim = [L for L in (6.0, 8.0, 10.0, 12.0) if L <= Lt]
    if max(lim) < Lt - 0.75: lim.append(Lt)
    return lim

def evaluate_and_advance(s, runs):
    """called when all tasks of the current phase are done. Mutates s (adds tasks / changes phase)."""
    ph = s["phase"]
    if ph == "F":
        ps = pairs_by_limit(runs, ("F",)).get(8.0, [])
        k = sum(1 for p in ps if p["d1"] > 0); n = len(ps)
        s["notes"].append(f"{ts()} fail-fast at 8 GiB: {k}/{n} pairs direct faster (D1), median {pct(st.median([p['d1'] for p in ps])) if ps else float('nan'):+.1f}%")
        if n >= 6:
            if k >= 5 and st.median([p["d1"] for p in ps]) > 0: s["phase"] = "A"
            else: s["phase"] = "FAILFAST_NOT_REPRODUCED"
        elif n >= 4 and k == n: s["phase"] = "A"
        elif n >= 4 and k <= 1: s["phase"] = "FAILFAST_NOT_REPRODUCED"
        else:
            add_pair(s, "F", 8.0, 5, "AB"); add_pair(s, "F", 8.0, 6, "BA"); return
        if s["phase"] == "A":
            lims = coarse_limits(s)
            for r in range(1, 7):
                order = lims[:]; random.Random(SEED + r).shuffle(order)
                for L in order:
                    if L == 8.0 and r <= n: continue    # fail-fast pairs at 8 GiB count as rounds 1..n
                    add_pair(s, "A", L, r, "AB" if r % 2 else "BA")
                    if r == 1 and L != 8.0: add_auto(s, "A", L)
    elif ph == "A":
        pl = pairs_by_limit(runs, ("F", "A"))
        cx = crossover(pl, "d1"); s["coarse_crossover"] = cx
        lims = sorted(pl); S = summarize(pl); br = None
        for L0, L1 in zip(lims, lims[1:]):
            if (S[L0]["d1"][0] > 0) != (S[L1]["d1"][0] > 0): br = (L0, L1); break
        s["bracket"] = br
        if br is None:
            s["phase_c_needed"] = True
            allpos = all(S[L]["d1"][0] > 0 for L in lims)
            s["notes"].append(f"{ts()} coarse sweep: no sign change; direct {'wins' if allpos else 'loses'} decode at every reachable point -> report a bound; phase C needed")
            aaL = 8.0
        else:
            s["notes"].append(f"{ts()} coarse bracket {br}, r*~{cx.get('r_star')}")
            aaL = min(br, key=lambda L: abs(S[L]["d1"][0]))
        for r in range(1, 7): add_pair(s, "AA", aaL, r, "AB", kind="aa")
        s["phase"] = "AA"
    elif ph == "AA":
        s["phase"] = "R"
        br = s.get("bracket")
        if br:
            L0, L1 = br; step = (L1 - L0) / 4
            new = sorted(set(round((L0 + k * step) * 4) / 4 for k in (1, 2, 3)) - {L0, L1})
            for r in range(1, 7):
                order = new[:]; random.Random(SEED + 100 + r).shuffle(order)
                for L in order: add_pair(s, "R", L, r, "AB" if r % 2 else "BA")
            for L in (L0, L1):
                for r in range(7, 11): add_pair(s, "R", L, r, "AB" if r % 2 else "BA")
        if not any(t["phase"] == "R" for t in s["tasks"]): evaluate_and_advance(s, runs)
    elif ph == "R":
        s["phase"] = "B"
        pl = pairs_by_limit(runs, ("F", "A", "R")); s["final_crossover_d1"] = crossover(pl, "d1"); s["final_crossover_d2"] = crossover(pl, "d2")
        br = s.get("bracket"); rs = s["final_crossover_d1"].get("r_star")
        if br and rs and s.get("expected_mapped_gib"):
            mid = round((s["expected_mapped_gib"] / rs + 0.35) * 4) / 4
            lims = sorted({br[0], min(max(mid, br[0]), br[1]), br[1]})
        else: lims = [6.0, 8.0, 10.0]
        s["phaseB_limits"] = lims
        for r in range(1, 6):
            order = [(L, m) for L in lims for m in ("plain", "enc")]; random.Random(SEED + 200 + r).shuffle(order)
            for L, m in order: add_pair(s, "B", L, r, "AB" if r % 2 else "BA", model=m)
    elif ph == "B":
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
def analyze(s=None):
    s = s or load_state(); runs = load_runs(); os.makedirs(f"{P}/analysis", exist_ok=True)
    out = {"t": ts(), "phase": s["phase"], "sha_pin": SHA_PIN, "L_top": s.get("L_top"), "expected_mapped_gib": s.get("expected_mapped_gib"),
           "runs_total": len(runs), "runs_valid": sum(1 for r in runs if r.get("valid")), "notes": s.get("notes", []), "blocks": s.get("blocks", [])}
    pl = pairs_by_limit(runs, ("F", "A", "R", "B")); out["enc_by_limit"] = summarize(pl)
    out["crossover_d1"] = crossover(pl, "d1") if pl else None; out["crossover_d2"] = crossover(pl, "d2") if pl else None
    out["plain_by_limit"] = summarize(pairs_by_limit(runs, ("B",), model="plain"))
    aa = pairs_by_limit(runs, ("AA",), kind="aa"); out["aa"] = summarize(aa)
    out["auto"] = [{"limit": r["limit"], "ratio": r.get("ratio"), "auto_decision_computed": r.get("auto_decision"), "auto_logged": r.get("dio_logged"),
                    "r1_tps": (r.get("r1") or {}).get("timings", {}).get("predicted_per_second")} for r in runs if r.get("kind") == "auto"]
    out["auto_decision_by_limit"] = {}
    for r in runs:
        if r.get("ratio"): out["auto_decision_by_limit"].setdefault(str(r["limit"]), set()).add((round(r["ratio"], 3), r["auto_decision"]))
    out["auto_decision_by_limit"] = {k: sorted(v) for k, v in out["auto_decision_by_limit"].items()}
    ref = {}
    for r in runs:
        if r.get("valid") and r.get("model", "enc") == "enc" and r.get("r1"): ref.setdefault("r1", {}).setdefault(r["r1"]["tok_sha"], 0); ref["r1"][r["r1"]["tok_sha"]] += 1
        if r.get("valid") and r.get("model", "enc") == "enc" and r.get("r2"): ref.setdefault("r2", {}).setdefault(r["r2"]["tok_sha"], 0); ref["r2"][r["r2"]["tok_sha"]] += 1
    out["identity_distinct_outputs"] = {k: sorted(v.values(), reverse=True) for k, v in ref.items()}
    out["invalid"] = [{"id": r["id"], "why": r["why"]} for r in runs if not r.get("valid")][-20:]
    json.dump(out, open(f"{P}/analysis/summary.json", "w"), indent=1, default=str)
    md = [f"# Saint direct-I/O crossover: status ({out['t']} MST)", "", f"- phase: **{s['phase']}**   build {SHA_PIN[:9]}   driver pid: {rd(LOCK).strip() or '-'}",
          f"- runs: {out['runs_valid']} valid / {out['runs_total']} total   L_top={s.get('L_top')}   expected mapped experts {s.get('expected_mapped_gib')} GiB",
          f"- HALT file: {'YES - ' + rd(HALT).strip() if os.path.exists(HALT) else 'no'}", "", "## Notes"] + [f"- {n}" for n in out["notes"]]
    md += ["", "## Encrypted (LUKS/btrfs) by limit: positive % = direct I/O faster", "| limit GiB | logged ratio | n | D1 decode % [95% CI] | pos | D2 decode % | prompt % | mmap/direct D1 t/s | mmap/direct prompt s | identical r1/r2 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for L, e in out["enc_by_limit"].items():
        md.append(f"| {L:g} | {e['ratio']:.2f} | {e['n']} | {e['d1_pct'][0]:+.1f} [{e['d1_pct'][1]:+.1f}, {e['d1_pct'][2]:+.1f}] | {e['d1_pos']}/{e['n']} | {e['d2_pct'][0]:+.1f} [{e['d2_pct'][1]:+.1f}, {e['d2_pct'][2]:+.1f}] | {e['dp_pct'][0]:+.1f} | {e['mmap_r1']:.2f}/{e['dio_r1']:.2f} | {e['mmap_prompt_s']:.1f}/{e['dio_prompt_s']:.1f} | {e['identical_pairs_r1']}/{e['identical_pairs_r2']} of {e['n']} |")
    for name in ("crossover_d1", "crossover_d2"):
        c = out[name]; md.append(f"- {name}: r* = {c and c.get('r_star')}, CI95 {c and c.get('ci95')}")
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
    s = load_state()
    if not s.get("expected_mapped_gib"): s["expected_mapped_gib"] = expert_bytes(MODEL_ENC) / 2**30
    init_phase(s); save_state(s); analyze(s)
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
        b = {"start": ts(), "runs": 0}; s["blocks"].append(b); save_state(s)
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
                s["L_top"] = max(8.0, min(12.0, math.floor((ma - 1.5) * 2) / 2)); s["notes"].append(f"{ts()} MemAvailable {ma:.2f} GiB with production stopped -> L_top {s['L_top']}")
                save_state(s)
            max_run = 240
            while True:
                if now() - t_b > BLOCK_MAX_S - max_run - 60: b["end_reason"] = "block time"; break
                if now() >= t_end - 15 * 60: b["end_reason"] = "window end"; break
                if os.path.exists(STOPFILE): stop_night = "STOP file"; break
                t = next_task(s)
                if t is None:
                    ph_before = s["phase"]; ntask_before = len(s["tasks"])
                    evaluate_and_advance(s, load_runs()); save_state(s); analyze(s)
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
                tc = temps()
                if max([v for k, v in tc.items() if k.startswith("nvme")] or [0]) >= 70 or tc.get("cpu", 0) >= 85:
                    log("hot, pausing 10 min", tc); time.sleep(600); tc = temps()
                    if max([v for k, v in tc.items() if k.startswith("nvme")] or [0]) >= 75: stop_night = f"thermal {tc}"; break
                if game_running(): stop_night = "GAME"; break
                if sessions_active() or sess_log_lines() != sl0 or qwen4_active(): stop_night = "Client session activity"; break
                for slot, mode in runs_of_task(t):
                    if t["runs"].get(slot, {}).get("valid"): continue
                    att = t["runs"].get(slot, {}).get("attempts", 0)
                    if att >= 2: continue
                    spec = {"id": f"{t['pair']}-{slot}-a{att + 1}" + (f"-g{s['gen']}" if s.get("gen", 1) > 1 else ""), "pair": t["pair"], "slot": slot, "phase": t["phase"], "limit": t["limit"], "mode": mode,
                            "model": t["model"], "kind": t["kind"], "round": t["round"], "n1": 64, "n2": 256, "expected_mapped_gib": s["expected_mapped_gib"]}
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
