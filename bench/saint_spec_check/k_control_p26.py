"""P26 control: does the STOCK reference llama-server (same tree as saint-spec) keep greedy output
when it drafts with the same MTP file (draft-mtp, n-max 3)? Compares against the P18 no-draft
reference tokens (bench/saint-spec-p18-k0-20261211/reference.json). Creates a NEW --out dir; deletes nothing."""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_check as rc

P18 = "/home/jin/saint-update2-20261210-1905/repo/bench/saint-spec-p18-k0-20261211"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-max", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out)
    ref = json.load(open(os.path.join(P18, "reference.json")))
    url = "http://127.0.0.1:%d" % rc.PORT
    results = {}
    for pid in ("code", "prose", "long"):
        text = open(os.path.join(P18, "prompt-%s.txt" % pid)).read()
        log = open(os.path.join(a.out, "server-%s.log" % pid), "x")
        proc = subprocess.Popen([rc.REF_SERVER, "-m", rc.MODEL, "-c", "8192", "-np", "1",
                                 "-ngl", "99", "--n-cpu-moe", "22", "-fa", "on",
                                 "--cache-ram", "0", "--host", "127.0.0.1",
                                 "--port", str(rc.PORT), "--metrics", "-b", "4096",
                                 "-md", rc.MTP_FILE, "--spec-type", "draft-mtp",
                                 "--spec-draft-n-max", str(a.n_max)],
                                stdout=log, stderr=subprocess.STDOUT, env=rc.REF_ENV)
        try:
            if not rc.wait_health(url, proc):
                results[pid] = {"error": "server did not load"}
                continue
            got = rc.greedy_one(url, {"id": pid, "class": pid, "prompt": text}, 256)
        finally:
            proc.terminate()
            proc.wait()
            log.close()
            time.sleep(6)
        rt = ref[pid]["tokens"]
        ct = got["tokens"]
        first = next((i for i in range(min(len(rt), len(ct))) if rt[i] != ct[i]), None)
        if first is None and len(rt) != len(ct):
            first = min(len(rt), len(ct))
        got["first_diff"] = first
        got["identical"] = first is None
        got["ref_md5"] = ref[pid]["tokens_md5"]
        results[pid] = got
        print(pid, "identical" if first is None else "first diff at %d" % first, "decode_tps", got.get("decode_tps"))
    with open(os.path.join(a.out, "result.json"), "x") as f:
        json.dump({"n_max": a.n_max, "results": results}, f, indent=1)

if __name__ == "__main__":
    main()
