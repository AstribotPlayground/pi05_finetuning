import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

# green beans HDF5 -> one npz per trimmed episode (state, action, JPEG bytes), read back and compared with the HDF5
# one shard of the episodes (episodes[shard::num_shards]); skips episodes already staged
# usage: python stage_parallel.py RAW_DIR TRIM_JSON OUT_DIR SHARD NUM_SHARDS
RAW = Path(sys.argv[1])
TRIM = Path(sys.argv[2])
OUT = Path(sys.argv[3])
SHARD, NUM_SHARDS = int(sys.argv[4]), int(sys.argv[5])
CAMS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]

OUT.mkdir(parents=True, exist_ok=True)
trim = json.load(open(TRIM))
episodes = sorted(int(k) for k in trim)[SHARD::NUM_SHARDS]
t0 = time.time()
for episode in episodes:
    if (OUT / f"ep_{episode}.npz").exists():
        continue
    start, end = trim[str(episode)]["start"], trim[str(episode)]["end"]
    arrays = {}
    with h5py.File(RAW / f"episode_{episode}.hdf5", "r") as f:
        arrays["qpos"] = f["observations/qpos"][start:end + 1]          # (T, 14) float32
        arrays["action"] = f["action"][start:end + 1]                   # (T, 14) float32
        for cam in CAMS:
            jpegs = f[f"observations/images/{cam}"][start:end + 1]      # (T,) uint8 arrays
            arrays[f"{cam}_offsets"] = np.concatenate([[0], np.cumsum([len(j) for j in jpegs])]).astype(np.int64)   # (T + 1,)
            arrays[f"{cam}_bytes"] = np.concatenate(jpegs).astype(np.uint8)   # (sum of jpeg sizes,)
    arrays["start"] = np.array(start)
    arrays["end"] = np.array(end)
    np.savez(OUT / f"ep_{episode}.s{SHARD}.tmp.npz", **arrays)

    back = np.load(OUT / f"ep_{episode}.s{SHARD}.tmp.npz")
    with h5py.File(RAW / f"episode_{episode}.hdf5", "r") as f:
        assert np.array_equal(back["qpos"].view(np.uint32), f["observations/qpos"][start:end + 1].view(np.uint32))
        assert np.array_equal(back["action"].view(np.uint32), f["action"][start:end + 1].view(np.uint32))
        for cam in CAMS:
            raw = f[f"observations/images/{cam}"][start:end + 1]
            off = back[f"{cam}_offsets"]
            for k in range(len(raw)):
                assert back[f"{cam}_bytes"][off[k]:off[k + 1]].tobytes() == raw[k].tobytes()
    (OUT / f"ep_{episode}.s{SHARD}.tmp.npz").rename(OUT / f"ep_{episode}.npz")
    print(f"staged ep {episode} frames {end - start + 1} elapsed {time.time() - t0:.0f} s", flush=True)
print(f"STAGED shard {SHARD}/{NUM_SHARDS} in {time.time() - t0:.0f} s", flush=True)
