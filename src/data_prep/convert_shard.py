import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

# staged green beans episodes -> LeRobot dataset, one contiguous block of episodes per shard; merge.py joins the blocks in order
# usage: python convert_shard.py STAGE_DIR TRIM_JSON OUT_ROOT SHARD NUM_SHARDS
STAGE = Path(sys.argv[1])
TRIM = Path(sys.argv[2])
ROOT = Path(sys.argv[3])
SHARD, NUM_SHARDS = int(sys.argv[4]), int(sys.argv[5])
REPO_ID = f"local/aloha_green_beans_s{SHARD}"
TASK = "Pick up the green beans can and place it in the green bowl."
FPS = 30
CAMS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper"]
NAMES = [f"left_{j}" for j in JOINTS] + [f"right_{j}" for j in JOINTS]
REPLACE = {(140, "cam_high", 289): 288}                                  # (episode, camera, raw frame) -> raw frame whose image is used

features = {
    "observation.state": {"dtype": "float32", "shape": (14,), "names": NAMES},
    "action": {"dtype": "float32", "shape": (14,), "names": NAMES},
}
for cam in CAMS:
    features[f"observation.images.{cam}"] = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}

trim = json.load(open(TRIM))
all_episodes = sorted(int(k) for k in trim)
size = -(-len(all_episodes) // NUM_SHARDS)
episodes = all_episodes[SHARD * size:(SHARD + 1) * size]                # contiguous block keeps the original order after merging

dataset = LeRobotDataset.create(
    repo_id=REPO_ID,
    fps=FPS,
    features=features,
    root=ROOT,
    robot_type="aloha",
    use_videos=True,
    image_writer_threads=4,
    encoder_threads=2,
)

source = []
t0 = time.time()
for new_index, episode in enumerate(episodes):
    start, end = trim[str(episode)]["start"], trim[str(episode)]["end"]
    waited = 0
    while not (STAGE / f"ep_{episode}.npz").exists():
        assert waited < 1800, f"staged episode {episode} not found"
        time.sleep(3)
        waited += 3
    staged = np.load(STAGE / f"ep_{episode}.npz")
    assert int(staged["start"]) == start and int(staged["end"]) == end
    qpos, action = staged["qpos"], staged["action"]                      # (T, 14) float32
    jpegs = {cam: (staged[f"{cam}_bytes"], staged[f"{cam}_offsets"]) for cam in CAMS}

    for k, t in enumerate(range(start, end + 1)):
        frame = {"observation.state": qpos[k], "action": action[k], "task": TASK}
        for cam in CAMS:
            data, offsets = jpegs[cam]
            s = REPLACE.get((episode, cam, t), t) - start
            frame[f"observation.images.{cam}"] = np.asarray(Image.open(io.BytesIO(data[offsets[s]:offsets[s + 1]].tobytes())).convert("RGB"))   # (480, 640, 3) uint8
        dataset.add_frame(frame)

    dataset.save_episode()
    source.append(dict(source_episode=episode, source_file=f"episode_{episode}.hdf5", start=start, end=end, length=end - start + 1))
    print(f"shard {SHARD}: {new_index + 1}/{len(episodes)} raw ep {episode} frames {end - start + 1} elapsed {time.time() - t0:.0f} s", flush=True)

dataset.finalize()
json.dump(source, open(ROOT / "meta" / "shard_source.json", "w"), indent=1)
print(f"SHARD DONE {SHARD} episodes {len(source)} frames {sum(s['length'] for s in source)} in {time.time() - t0:.0f} s", flush=True)
