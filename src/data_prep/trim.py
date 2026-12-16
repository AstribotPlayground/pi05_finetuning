# green beans: cut the still frames at the start and end of every episode
# usage: python trim.py RAW_DIR OUT_JSON
import glob
import json
import re
import sys

import h5py
import numpy as np

RAW, OUT = sys.argv[1], sys.argv[2]
DROP = [40]                                                     # not a demonstration: a person moves the can, the robot never grasps
JOINT_TH = 0.005                                                # rad per step, audit's "moving" threshold
GRIPPER_TH = 0.0005                                             # m per step
GRIPPERS = [6, 13]

files = sorted(glob.glob(f"{RAW}/episode_*.hdf5"), key=lambda f: int(re.findall(r"\d+", f.split("/")[-1])[0]))
trim, kept_total, raw_total = {}, 0, 0
for f in files:
    episode = int(re.findall(r"\d+", f.split("/")[-1])[0])
    qpos = h5py.File(f)["observations/qpos"][()]                # (T, 14)
    raw_total += len(qpos)
    if episode in DROP:
        continue
    step = np.abs(np.diff(qpos, axis=0))                        # (T-1, 14): |qpos[t+1] - qpos[t]|
    th = np.full(14, JOINT_TH)
    th[GRIPPERS] = GRIPPER_TH
    moving = (step > th).any(axis=1)                            # (T-1,)
    first, last = int(np.argmax(moving)), int(len(moving) - 1 - np.argmax(moving[::-1]))
    trim[episode] = dict(start=first, end=last, length=len(qpos), kept=last - first + 1)   # keep frames start..end inclusive
    kept_total += last - first + 1

json.dump(trim, open(OUT, "w"), indent=1)
starts = np.array([v["start"] for v in trim.values()])
ends = np.array([v["length"] - 1 - v["end"] for v in trim.values()])
kept = np.array([v["kept"] for v in trim.values()])
print(f"episodes kept {len(trim)} of {len(files)} (dropped {DROP})")
print(f"frames: raw {raw_total}, kept {kept_total} ({kept_total / raw_total:.1%}), removed {raw_total - kept_total}")
print(f"trimmed at start: median {np.median(starts):.0f}, max {starts.max()}; at end: median {np.median(ends):.0f}, max {ends.max()}")
print(f"kept episode length: min {kept.min()}, median {np.median(kept):.0f}, max {kept.max()}")
print("episode 140 keeps frames", trim[140]["start"], "..", trim[140]["end"], "-> corrupted frame 289 inside:", trim[140]["start"] <= 289 <= trim[140]["end"])
