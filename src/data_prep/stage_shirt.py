"""fold_green_shirt -> one npz per episode for build_shirt.py.
trim: same rule as trim.py. arm joints: as retime_build.py (uniform clock fitted to the 3 camera stamps, Savitzky-Golay
7/3, exact re-timed pose kept near the arm's OWN gripper crossings of 0.069). grippers and images as recorded.
usage: python stage_shirt.py RAW_DIR OUT_DIR [EPISODES...]
"""
import glob
import os
import re
import sys

import h5py
import numpy as np
from scipy.signal import savgol_filter

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
CAMS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
JOINT_TH, GRIPPER_TH = 0.005, 0.0005                                     # trim.py
HOLD, RAMP, THR = (10, 5), 10, 0.069                                     # retime_build.py
ARMS = [(list(range(0, 6)), 3, 0, 6), (list(range(7, 13)), 5, 2, 13)]   # joint dims, timestamps col, action_timestamps col, own gripper
ARM = list(range(0, 6)) + list(range(7, 13))

files = sorted(glob.glob(f"{RAW}/episode_*.hdf5"), key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[0]))
eps = [int(e) for e in sys.argv[3:]] or [int(re.findall(r"\d+", os.path.basename(f))[0]) for f in files]
for ep in eps:
    with h5py.File(f"{RAW}/episode_{ep}.hdf5", "r") as h:
        q, a = h["observations/qpos"][:].astype(np.float64), h["action"][:].astype(np.float64)   # [T, 14]
        ts, ats = h["timestamps"][:], h["action_timestamps"][:]                                  # [T, 7], [T, 4] s
        jpegs = {c: h[f"observations/images/{c}"][:] for c in CAMS}                             # [T] uint8 arrays
    T = len(q)
    assert np.array_equal(a[:-1], q[1:]), "action is not the next qpos"

    step = np.abs(np.diff(q, axis=0))                                    # [T-1, 14]  trim.py
    th = np.full(14, JOINT_TH)
    th[[6, 13]] = GRIPPER_TH
    moving = (step > th).any(1)                                          # [T-1]
    s, e = int(np.argmax(moving)), int(len(moving) - 1 - np.argmax(moving[::-1]))

    slope, icpt = np.polyfit(np.arange(T), ts[:, :3].mean(1), 1)
    tq = icpt + slope * np.arange(T + 1)                                 # [T+1] frame clock, one extra for the last action
    arm, clamped = np.zeros((T + 1, 14)), 0
    k = np.arange(T + 1)
    for dims, c, ac, gd in ARMS:
        t = np.concatenate([ts[:, c], ats[-1:, ac]])                     # [T+1] sample times
        v = np.concatenate([q[:, dims], a[-1:, dims]])                   # [T+1, 6]
        assert np.all(np.diff(t) > 0)
        rt = np.stack([np.interp(tq, t, v[:, i]) for i in range(6)], 1)  # [T+1, 6]
        clamped += int(((tq[s:e + 2] < t[0]) | (tq[s:e + 2] > t[-1])).sum())
        sg = savgol_filter(rt, 7, 3, axis=0)                             # [T+1, 6]
        g = np.concatenate([q[:, gd], a[-1:, gd]])                       # [T+1] this arm's gripper as recorded
        ev = np.where(((g[:-1] >= THR) & (g[1:] < THR)) | ((g[:-1] < THR) & (g[1:] >= THR)))[0]
        dist = np.full(T + 1, 1e9)
        for c0 in ev:
            dist = np.minimum(dist, np.where(k < c0, c0 - HOLD[0] - k, k - c0 - HOLD[1]))
        w = np.clip(dist / RAMP, 0, 1)[:, None]                          # [T+1, 1] 0 = exact re-timed pose
        arm[:, dims] = rt + w * (sg - rt)

    st, act = q[s:e + 1].copy(), a[s:e + 1].copy()                       # [L, 14] grippers stay as recorded
    st[:, ARM] = arm[s:e + 1, ARM]
    act[:, ARM] = arm[s + 1:e + 2, ARM]                                  # action = next frame's arm pose
    out = dict(state=st.astype(np.float32), action=act.astype(np.float32), start=s, end=e, length=T, clamped=clamped,
               ats_vs_next_ts=np.abs(ats[:-1][:, [0, 2]] - ts[1:][:, [3, 5]]).max())
    for c in CAMS:
        j = jpegs[c][s:e + 1]
        out[f"{c}_offsets"] = np.concatenate([[0], np.cumsum([len(x) for x in j])]).astype(np.int64)   # [L+1]
        out[f"{c}_bytes"] = np.concatenate(j).astype(np.uint8)
    np.savez(f"{OUT}/shirt_ep_{ep}.tmp.npz", **out)
    os.rename(f"{OUT}/shirt_ep_{ep}.tmp.npz", f"{OUT}/shirt_ep_{ep}.npz")
    d = st[:, ARM] - q[s:e + 1][:, ARM]
    print(f"ep {ep}: raw {T} frames, kept {s}..{e} ({e - s + 1}), clamped {clamped}, |arm change| p99 {np.percentile(np.abs(d), 99) * 1000:.2f} "
          f"max {np.abs(d).max() * 1000:.2f} mrad, ats-vs-next-ts max {out['ats_vs_next_ts'] * 1000:.2f} ms", flush=True)
print("STAGE_SHIRT_DONE")
