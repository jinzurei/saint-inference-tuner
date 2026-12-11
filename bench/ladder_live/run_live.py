import json, os, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from saint_observer import engines, engine_recommender as er, speed_ladder as sl
from saint_observer.ladder_defaults import laplace_current, laplace_upgrades
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out-" + time.strftime("%Y%m%d-%H%M%S"))
os.makedirs(out)
q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split(", ")
mem = {}
for line in open("/proc/meminfo"):
    k, v = line.split(":"); mem[k] = int(v.split()[0])
machine = {"gpu_name": q[0], "vram_mb": int(q[1]), "ram_mb": mem["MemTotal"] // 1024}
memory = {"free_vram_bytes": int(q[2]) * 1048576, "free_ram_bytes": mem["MemAvailable"] * 1024,
          "total_vram_bytes": int(q[1]) * 1048576}
model = {"path": "/home/jin/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"}
det = engines.detect_all()
res = er.recommend(machine, model, detected=det, measured_current=laplace_current(), upgrades=laplace_upgrades(), memory=memory)
lad = sl.build_ladder(laplace_current(), laplace_upgrades(), memory=memory)
with open(os.path.join(out, "machine.json"), "x") as f: json.dump({"machine": machine, "memory": memory, "detected": det}, f, indent=1, default=str)
with open(os.path.join(out, "recommend.txt"), "x") as f: f.write(er.render_text(res))
with open(os.path.join(out, "ladder.txt"), "x") as f: f.write(sl.render_text(lad))
print(json.dumps(machine)); print("detected:", [(d.get("name"), d.get("found", d.get("installed"))) for d in det])
print(er.render_text(res)); print("----"); print(sl.render_text(lad)); print("OUT", out)

