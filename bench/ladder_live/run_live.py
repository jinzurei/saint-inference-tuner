"""Live ladder + engine recommendation run (P12/P13 harness).

Read-only: it queries nvidia-smi for the GPU name and memory figures and
reads the GGUF model header; it never starts a model or a server, never
installs anything, and writes only into a fresh, uniquely named output
directory (an existing --out is never reused or emptied; a -1, -2, ...
suffix is picked instead).
"""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from saint_observer import engines, engine_recommender as er, gpu_bandwidth as gbw, oslayer, speed_ladder as sl
from saint_observer.ladder_defaults import laplace_current, laplace_upgrades

DEFAULT_MODEL = "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"


def fresh_dir(base):
    """A fresh directory at base, or base-1, base-2, ... when the plain name
    is taken. Nothing existing is touched."""
    path, n = base, 0
    while os.path.exists(path):
        n += 1
        path = "%s-%d" % (base, n)
    os.makedirs(path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=("Live ladder + engine recommendation run. Read-only: "
                     "queries nvidia-smi and reads the GGUF header; never "
                     "starts a model or server; writes only into a fresh "
                     "output directory."))
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="GGUF model file whose header is read (default: %(default)s)")
    ap.add_argument("--out", default=None,
                    help="output directory; default is a fresh "
                         "out-<timestamp> directory next to this script")
    ap.add_argument("--bytes-per-token-gb", type=float, default=None,
                    help="active weight bytes read per generated token "
                         "(decimal GB); with a known GPU this adds the "
                         "roofline ceiling line to the ladder")
    ap.add_argument("--measured-bandwidth-gbs", type=float, default=None,
                    help="measured memory bandwidth (decimal GB/s); default "
                         "is the spec-sheet ceiling from the known-GPU "
                         "table, labeled as such")
    args = ap.parse_args(argv)

    out = fresh_dir(args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "out-" + time.strftime("%Y%m%d-%H%M%S")))
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                        "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().split(", ")
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":"); mem[k] = int(v.split()[0])
    machine = {"gpu_name": q[0], "vram_mb": int(q[1]), "ram_mb": mem["MemTotal"] // 1024}
    memory = {"free_vram_bytes": int(q[2]) * 1048576, "free_ram_bytes": mem["MemAvailable"] * 1024,
              "total_vram_bytes": int(q[1]) * 1048576}
    model = {"path": args.model}
    det = engines.detect_all()
    bpt = args.bytes_per_token_gb * 1e9 if args.bytes_per_token_gb else None
    mbw = (args.measured_bandwidth_gbs * 1e9
           if args.measured_bandwidth_gbs else None)
    roofline = (gbw.roofline_for(machine["gpu_name"], bpt,
                                 measured_bytes_per_s=mbw)
                if bpt is not None else None)
    res = er.recommend(machine, model, detected=det, measured_current=laplace_current(),
                       upgrades=laplace_upgrades(), memory=memory,
                       bytes_per_token=bpt, measured_bandwidth_bytes_per_s=mbw,
                       os_sensor=oslayer.detect())
    lad = sl.build_ladder(laplace_current(), laplace_upgrades(), memory=memory,
                          roofline=roofline)
    with open(os.path.join(out, "machine.json"), "x") as f:
        json.dump({"machine": machine, "memory": memory, "detected": det}, f, indent=1, default=str)
    with open(os.path.join(out, "recommend.txt"), "x") as f:
        f.write(er.render_text(res))
    with open(os.path.join(out, "ladder.txt"), "x") as f:
        f.write(sl.render_text(lad))
    print(json.dumps(machine))
    print("detected:", [(d.get("name"), d.get("found", d.get("installed"))) for d in det])
    print(er.render_text(res)); print("----"); print(sl.render_text(lad)); print("OUT", out)


if __name__ == "__main__":
    main()
