"""RTC-Anything clothes_folding (LeRobot v3, 50 fps) -> one LeRobot v3 shard in our green-beans format:
- 30 fps: frame j at t = j/30; arm joints linear interpolation, grippers nearest 50 Hz sample, images nearest 50 Hz frame
- action[j] = state at (j+1)/30 (= our "next measured qpos"); the clock is closed by holding the last measured state
  (the last source action is not a measured state: > 0.05 rad off in 15 of 600 episodes)
- gripper x 0.1/0.07 (their open 0.07 m -> our open 0.1 m), clipped to [0, 0.1]
- arm joints smoothed like retime_build.py: Savitzky-Golay 7/3, exact pose kept near each arm's own gripper
  crossings of 0.069; grippers not smoothed
- only state, action and the 3 cameras; task "Fold the cloth."
usage: python build_rtc.py SRC_DIR OUT_ROOT SHARD NUM_SHARDS [MAX_EPISODES]   (SRC_DIR = RTC-Anything/clothes_folding)
"""
import json
import sys
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from lerobot.datasets.lerobot_dataset import LeRobotDataset

SRC = Path(sys.argv[1])
ROOT, SHARD, NUM_SHARDS = Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
LIMIT = int(sys.argv[5]) if len(sys.argv) > 5 else None
TASK = "Fold the cloth."
CAMS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper"]
NAMES = [f"left_{j}" for j in JOINTS] + [f"right_{j}" for j in JOINTS]
ARMS = [(list(range(0, 6)), 6), (list(range(7, 13)), 13)]               # joint dims, own gripper dim
SCALE, GMAX = 0.1 / 0.07, 0.1
HOLD, RAMP, THR = (10, 5), 10, 0.069                                     # retime_build.py
features = {"observation.state": {"dtype": "float32", "shape": (14,), "names": NAMES},
            "action": {"dtype": "float32", "shape": (14,), "names": NAMES}}
for cam in CAMS:
    features[f"observation.images.{cam}"] = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}


def resample(S, A):                                                      # [T, 14] 50 Hz -> state, action [J, 14] at 30 Hz
    T = len(S)
    J = int(np.floor(0.6 * T))                                           # frames j whose target (j+1)/30 <= T/50
    tq, t50 = np.arange(J + 1) / 30, np.arange(T + 1) / 50               # [J+1], [T+1]
    v = np.concatenate([S, S[-1:]]).astype(np.float64)                   # [T+1, 14] source clock closed by holding the last state
    out = v[np.rint(tq * 50).astype(int)]                                # [J+1, 14] nearest sample (kept for grippers)
    out[:, [6, 13]] = np.clip(out[:, [6, 13]] * SCALE, 0, GMAX)
    k = np.arange(J + 1)
    for dims, gd in ARMS:
        rt = np.stack([np.interp(tq, t50, v[:, d]) for d in dims], 1)    # [J+1, 6]
        sg = savgol_filter(rt, 7, 3, axis=0)
        g = out[:, gd]
        ev = np.where(((g[:-1] >= THR) & (g[1:] < THR)) | ((g[:-1] < THR) & (g[1:] >= THR)))[0]
        dist = np.full(J + 1, 1e9)
        for c in ev:
            dist = np.minimum(dist, np.where(k < c, c - HOLD[0] - k, k - c - HOLD[1]))
        w = np.clip(dist / RAMP, 0, 1)[:, None]                          # [J+1, 1] 0 = exact interpolated pose
        out[:, dims] = rt + w * (sg - rt)
    return out[:-1].astype(np.float32), out[1:].astype(np.float32), J


class Cam:                                                               # sequential decoder over one camera's mp4 files
    def __init__(self, key):
        self.key, self.path, self.frames = key, None, None

    def get(self, path, t):                                              # RGB frame [480, 640, 3] at file time t (s)
        if path != self.path or t < self.last - 1e-6 or t > self.last + 2.0:
            if path != self.path:
                self.container, self.path = av.open(str(path)), path
            self.container.seek(int(max(t - 1.0, 0) / self.container.streams.video[0].time_base), stream=self.container.streams.video[0])
            self.frames, self.last = self.container.decode(video=0), -1.0
        for f in self.frames:
            self.last = f.time
            if f.time >= t - 1e-3:
                assert abs(f.time - t) < 1e-3, f"{path}: wanted {t:.4f} s, decoder gave {f.time:.4f} s"
                return f.to_ndarray(format="rgb24")
        raise RuntimeError(f"{path}: no frame at {t:.4f} s")


work = []                                                                # (source shard dir, episode index), in source order
for sd in sorted(SRC.glob("shard_*")):
    meta = pd.read_parquet(sd / "meta/episodes/chunk-000/file-000.parquet")
    work += [(sd, int(e)) for e in meta["episode_index"]]
work = work[:LIMIT]
size = -(-len(work) // NUM_SHARDS)
work = work[SHARD * size:(SHARD + 1) * size]

dataset = LeRobotDataset.create(repo_id=f"local/rtc_clothes_30hz_s{SHARD}", fps=30, features=features, root=ROOT,   # PNG path as convert_shard.py:
                                robot_type="aloha", use_videos=True, image_writer_threads=4, encoder_threads=2)   # streaming drops frames when the CPU is busy
cams, cache, source, t0 = {c: Cam(c) for c in CAMS}, {}, [], time.time()
for sd, e in work:
    if sd not in cache:
        df = pd.read_parquet(sd / "data/chunk-000/file-000.parquet", columns=["observation.state", "action", "episode_index", "frame_index", "timestamp"])
        cache = {sd: (df, pd.read_parquet(sd / "meta/episodes/chunk-000/file-000.parquet").set_index("episode_index"))}
    df, meta = cache[sd]
    d = df[df["episode_index"] == e]
    assert np.array_equal(d["frame_index"].to_numpy(), np.arange(len(d))) and np.allclose(d["timestamp"].to_numpy(), np.arange(len(d)) / 50, atol=1e-4)
    S, A = np.stack(d["observation.state"].to_numpy()), np.stack(d["action"].to_numpy())   # [T, 14]
    state, action, J = resample(S, A)
    m = meta.loc[e]
    files = {c: sd / f"videos/observation.images.{c}/chunk-{int(m[f'videos/observation.images.{c}/chunk_index']):03d}/file-{int(m[f'videos/observation.images.{c}/file_index']):03d}.mp4" for c in CAMS}
    for j in range(J):
        i = int(np.rint(j * 50 / 30))                                    # nearest 50 Hz source frame
        frame = {"observation.state": state[j], "action": action[j], "task": TASK}
        for c in CAMS:
            frame[f"observation.images.{c}"] = cams[c].get(files[c], float(m[f"videos/observation.images.{c}/from_timestamp"]) + i / 50)
        dataset.add_frame(frame)
    dataset.save_episode()
    source.append(dict(source_shard=sd.name, source_episode=e, source_frames=len(S), length=J))
    print(f"shard {SHARD}: {sd.name} ep {e} {len(S)} -> {J} frames, elapsed {time.time() - t0:.0f} s", flush=True)
dataset.finalize()
json.dump(source, open(ROOT / "meta" / "shard_source.json", "w"), indent=1)
print(f"SHARD DONE {SHARD} episodes {len(source)} frames {sum(s['length'] for s in source)} in {time.time() - t0:.0f} s", flush=True)
