import json

from saint_observer.engines.buckwell import launch_plan


plan = launch_plan(
    os_sensor={"os": "linux", "features": {"basalt": True}},
    model_path="/home/jin/models/qwen4-basalt-nvfp4/Qwen4-35B-A3B-NVFP4.basalt",
    tokens=[1, 2, 3],
)
print(json.dumps(plan["argv"]))
