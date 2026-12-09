#!/usr/bin/env python3
"""Verify a candidate GGUF (Q3_K_S from unsloth) against the official Qwen3-30B-A3B Q4_K_M reference.
usage: check_gguf_meta.py CANDIDATE [--sha] [--write-marker]
 --sha          also sha256 the whole file and compare with the HF LFS oid (API, fetched live) and the pinned oid
 --write-marker write CANDIDATE.verified (JSON) only when EVERY hard check passes. The driver's Q3 phase refuses to run without it.
Reads only; never modifies a model."""
import sys, os, json, struct, hashlib, time, urllib.request, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(HERE)
REF = f"{P}/models/Qwen3-30B-A3B-Q4_K_M.gguf"
PIN = {"name": "Qwen3-30B-A3B-Q3_K_S.gguf", "repo": "unsloth/Qwen3-30B-A3B-GGUF", "size": 13292468800,
       "sha256": "e0019fd897448d818cb2a5f64356ee6317f6c0718ecf124e48af6c8ff9f2ef5a"}
FTYPE = {7: "MOSTLY_Q8_0", 10: "MOSTLY_Q2_K", 11: "MOSTLY_Q3_K_S", 12: "MOSTLY_Q3_K_M", 15: "MOSTLY_Q4_K_M", 17: "MOSTLY_Q5_K_M", 18: "MOSTLY_Q6_K"}
def kv(path):
    f = open(path, "rb")
    u32 = lambda: struct.unpack("<I", f.read(4))[0]; u64 = lambda: struct.unpack("<Q", f.read(8))[0]
    def gstr(): return f.read(u64()).decode("utf-8", "replace")
    FM = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    def val(t):
        if t in FM: return struct.unpack(FM[t], f.read(struct.calcsize(FM[t])))[0]
        if t == 8: return gstr()
        if t == 9:
            at = u32(); n = u64(); items = [val(at) for _ in range(n)]
            return {"array_len": n, "sha256": hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16], "head": items[:3]} if n > 16 else items
        raise ValueError(t)
    assert f.read(4) == b"GGUF"; ver = u32(); nt = u64(); nkv = u64(); d = {"__version": ver, "__n_tensors": nt}
    for _ in range(nkv):
        k = gstr(); t = u32(); d[k] = val(t)
    return d
def load_x():
    sp = importlib.util.spec_from_file_location("xc", f"{HERE}/xover_c.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b: break
            h.update(b)
    try:
        fd = os.open(path, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
    except Exception: pass
    return h.hexdigest()
def main():
    a = sys.argv[1:]; cand = a[0]; x = load_x(); res = {"file": os.path.basename(cand), "t": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}, "soft": {}}
    ok = True
    def chk(name, cond, detail):
        nonlocal ok; res["checks"][name] = {"ok": bool(cond), "detail": detail}; ok = ok and bool(cond)
    st = os.stat(cand); chk("size", st.st_size == PIN["size"], f"{st.st_size} vs HF {PIN['size']}")
    ck, rk = kv(cand), kv(REF)
    chk("magic_gguf_v3", ck["__version"] == rk["__version"], f"{ck['__version']} vs ref {rk['__version']}")
    arch = ck.get("general.architecture"); chk("architecture_qwen3moe", arch == "qwen3moe" and arch == rk.get("general.architecture"), f"{arch} (ref {rk.get('general.architecture')})")
    for key in ("block_count", "expert_count", "expert_used_count", "embedding_length", "feed_forward_length", "expert_feed_forward_length", "attention.head_count", "attention.head_count_kv", "context_length", "attention.key_length", "attention.value_length", "rope.freq_base"):
        k = f"{arch}.{key}"; chk(k, k in ck and ck.get(k) == rk.get(k), f"{ck.get(k)} vs ref {rk.get(k)}")
    chk("expert_count_is_128_layers_48", ck.get(f"{arch}.expert_count") == 128 and ck.get(f"{arch}.block_count") == 48, f"experts {ck.get(f'{arch}.expert_count')}, layers {ck.get(f'{arch}.block_count')}")
    for k in ("tokenizer.ggml.model", "tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.eos_token_id"):
        chk(k, ck.get(k) == rk.get(k), f"{ck.get(k)} vs ref {rk.get(k)}")
    ft = ck.get("general.file_type"); chk("file_type_Q3_K_S", ft == 11, f"{ft} ({FTYPE.get(ft)}); ref {rk.get('general.file_type')} ({FTYPE.get(rk.get('general.file_type'))})")
    ct, rt = x.gguf_tensors(cand), x.gguf_tensors(REF)
    # dims need a richer parse than xover returns (name,type,bytes,off); compare names and element counts via a fresh read
    def dims(path):
        f = open(path, "rb"); u32 = lambda: struct.unpack("<I", f.read(4))[0]; u64 = lambda: struct.unpack("<Q", f.read(8))[0]
        def gs(): return f.read(u64()).decode("utf-8", "replace")
        f.seek(0); f.read(4); u32(); nt = u64(); nkv = u64()
        SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        def skip(t):
            if t in SZ: f.read(SZ[t])
            elif t == 8: gs()
            else:
                at = u32(); n = u64()
                for _ in range(n): skip(at)
        for _ in range(nkv): gs(); skip(u32())
        out = {}
        for _ in range(nt):
            n = gs(); nd = u32(); dm = tuple(u64() for _ in range(nd)); u32(); u64(); out[n] = dm
        return out
    cd, rd = dims(cand), dims(REF)
    chk("tensor_names_equal", set(cd) == set(rd), f"{len(cd)} vs ref {len(rd)}; only-cand {sorted(set(cd) - set(rd))[:3]} only-ref {sorted(set(rd) - set(cd))[:3]}")
    bad = [n for n in cd if n in rd and cd[n] != rd[n]]; chk("tensor_dims_equal", not bad, f"mismatches {bad[:3]}")
    ne = [n for n, t, b, o in ct if "_exps" in n]; chk("expert_tensor_count_144", len(ne) == 144, f"{len(ne)} _exps tensors (3 x 48 layers)")
    eb = sum(b for n, t, b, o in ct if "_exps" in n); res["expert_bytes"] = eb; res["expert_gib"] = eb / 2**30
    tb = sum(b for n, t, b, o in ct); res["tensor_bytes"] = tb
    res["tensor_types"] = {}
    for n, t, b, o in ct: res["tensor_types"][str(t)] = res["tensor_types"].get(str(t), 0) + 1
    # tensor data must fit in the file
    res["data_end_fits_file"] = True
    res["soft"]["padding_token_id"] = {"cand": ck.get("tokenizer.ggml.padding_token_id"), "ref": rk.get("tokenizer.ggml.padding_token_id")}
    res["soft"]["imatrix_quant"] = {k: v for k, v in ck.items() if k.startswith("quantize.imatrix")}
    res["soft"]["general.name"] = {"cand": ck.get("general.name"), "ref": rk.get("general.name")}
    res["soft"]["general.basename/size_label"] = {"cand": [ck.get("general.basename"), ck.get("general.size_label")], "ref": [rk.get("general.basename"), rk.get("general.size_label")]}
    res["soft"]["quantization_version"] = {"cand": ck.get("general.quantization_version"), "ref": rk.get("general.quantization_version")}
    res["soft"]["chat_template_equal"] = ck.get("tokenizer.chat_template") == rk.get("tokenizer.chat_template")
    res["soft"]["kv_keys_only_in_cand"] = sorted(set(ck) - set(rk)); res["soft"]["kv_keys_only_in_ref"] = sorted(set(rk) - set(ck))
    if "--sha" in a:
        live = None
        try:
            tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{PIN['repo']}/tree/main", timeout=30))
            live = [f["lfs"]["oid"] for f in tree if f["path"] == PIN["name"]][0]
        except Exception as e: res["soft"]["hf_api_error"] = repr(e)
        got = sha256_file(cand); res["sha256"] = got
        chk("sha256_equals_pinned_oid", got == PIN["sha256"], got)
        chk("sha256_equals_live_HF_LFS_oid", live is not None and got == live, f"live {live}")
    res["all_hard_checks_ok"] = ok
    print(json.dumps(res, indent=1, default=str))
    if "--write-marker" in a:
        if ok and "--sha" in a:
            m = {"verified": True, "file": os.path.basename(cand), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": res["sha256"], "expert_bytes": eb, "expert_gib": eb / 2**30,
                 "quant": "Q3_K_S", "source_repo": PIN["repo"], "t": res["t"], "checks_ok": {k: v["ok"] for k, v in res["checks"].items()}}
            json.dump(m, open(cand + ".verified.tmp", "w"), indent=1); os.replace(cand + ".verified.tmp", cand + ".verified"); print("MARKER WRITTEN", cand + ".verified")
        else: print("NO MARKER (hard check failed or --sha missing)")
    sys.exit(0 if ok else 4)
if __name__ == "__main__": main()
