"""Staged shirt episodes (stage_shirt.py) -> one LeRobot v3 shard: 30 fps, our green-beans format, task "Fold the cloth."
A contiguous block of episodes per shard keeps the episode order after merging.
usage: python build_shirt.py STAGE_DIR OUT_ROOT SHARD NUM_SHARDS
"""
import glob
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

STAGE, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
SHARD, NUM_SHARDS = int(sys.argv[3]), int(sys.argv[4])
TASK = "Fold the cloth."
CAMS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper"]
NAMES = [f"left_{j}" for j in JOINTS] + [f"right_{j}" for j in JOINTS]
features = {"observation.state": {"dtype": "float32", "shape": (14,), "names": NAMES},
            "action": {"dtype": "float32", "shape": (14,), "names": NAMES}}
for cam in CAMS:
    features[f"observation.images.{cam}"] = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}

eps = sorted(int(re.findall(r"\d+", Path(f).name)[0]) for f in glob.glob(f"{STAGE}/shirt_ep_*.npz") if ".tmp." not in f)
size = -(-len(eps) // NUM_SHARDS)
eps = eps[SHARD * size:(SHARD + 1) * size]
dataset = LeRobotDataset.create(repo_id=f"local/fold_green_shirt_rt_s{SHARD}", fps=30, features=features, root=ROOT,   # PNG path as convert_shard.py:
                                robot_type="aloha", use_videos=True, image_writer_threads=4, encoder_threads=2)   # streaming drops frames when the CPU is busy
source, t0 = [], time.time()
for ep in eps:
    z = np.load(f"{STAGE}/shirt_ep_{ep}.npz")
    state, action = z["state"], z["action"]                              # [L, 14] float32
    jpg = {cam: (z[f"{cam}_bytes"], z[f"{cam}_offsets"]) for cam in CAMS}   # read once per episode (npz re-reads on every access)
    for k in range(len(state)):
        frame = {"observation.state": state[k], "action": action[k], "task": TASK}
        for cam in CAMS:
            b, o = jpg[cam]
            frame[f"observation.images.{cam}"] = np.asarray(Image.open(io.BytesIO(b[o[k]:o[k + 1]].tobytes())).convert("RGB"))   # [480, 640, 3] uint8
        dataset.add_frame(frame)
    dataset.save_episode()
    source.append(dict(source_file=f"fold_green_shirt/episode_{ep}.hdf5", start=int(z["start"]), end=int(z["end"]), length=len(state)))
    print(f"shard {SHARD}: ep {ep} frames {len(state)} elapsed {time.time() - t0:.0f} s", flush=True)
dataset.finalize()
json.dump(source, open(ROOT / "meta" / "shard_source.json", "w"), indent=1)
print(f"SHARD DONE {SHARD} episodes {len(source)} frames {sum(s['length'] for s in source)} in {time.time() - t0:.0f} s", flush=True)
