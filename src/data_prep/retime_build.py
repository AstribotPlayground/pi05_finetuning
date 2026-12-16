import json
import sys

import h5py
import numpy as np
from scipy.signal import savgol_filter

# re-timed + smoothed arm joints for aloha_green_beans; grippers (dims 6, 13) are NOT touched
# arm joints: interpolated onto a uniform clock fitted to the 3 camera stamps, then Savitzky-Golay 7/3,
# except near right-gripper close/open events where the re-timed pose is kept exactly (blended in over 10 frames)
# usage: python retime_build.py RAW_DIR DATASET_ROOT OUT_NPZ   (DATASET_ROOT = aloha_green_beans written by merge.py)
RAW, ROOT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
src = json.load(open(f'{ROOT}/meta/source_map.json'))['episodes']
ARM_GROUPS = [(list(range(0, 6)), 3, 0), (list(range(7, 13)), 5, 2)]    # (dims, timestamps col, action_timestamps col)
ARM = list(range(0, 6)) + list(range(7, 13))
HOLD, RAMP, THR = (10, 5), 10, 0.069

state, action, epi, clamped = [], [], [], []
for m in src:
    with h5py.File(f"{RAW}/{m['source_file']}", 'r') as f:
        q, a = f['observations/qpos'][:].astype(np.float64), f['action'][:].astype(np.float64)   # [T, 14]
        ts, ats = f['timestamps'][:], f['action_timestamps'][:]            # [T, 7], [T, 4] s
    T, s, e = len(q), m['start'], m['end']
    n = np.arange(T)
    slope, icpt = np.polyfit(n, ts[:, :3].mean(1), 1)
    tq = icpt + slope * np.arange(T + 1)                                  # [T+1] frame clock, one extra for the last action

    rt = np.zeros((T + 1, 12))
    for dims, c, ac in ARM_GROUPS:
        t = np.concatenate([ts[:, c], ats[-1:, ac]])                       # [T+1] sample times
        v = np.concatenate([q[:, dims], a[-1:, dims]])                     # [T+1, 6]
        assert np.all(np.diff(t) > 0)
        out = [ARM.index(d) for d in dims]
        rt[:, out] = np.stack([np.interp(tq, t, v[:, i]) for i in range(6)], 1)
        bad = np.where((tq[s:e + 2] < t[0]) | (tq[s:e + 2] > t[-1]))[0] + s
        for b in bad:
            clamped.append((m['source_episode'], int(b), float(np.abs(np.diff(v, axis=0)).max(1)[min(b, T - 1)] * 30)))

    sg = savgol_filter(rt, 7, 3, axis=0)                                  # [T+1, 12]
    g = np.concatenate([q[:, 13], a[-1:, 13]])                            # [T+1] right gripper as recorded
    ev = np.where(((g[:-1] >= THR) & (g[1:] < THR)) | ((g[:-1] < THR) & (g[1:] >= THR)))[0]
    k = np.arange(T + 1)
    dist = np.full(T + 1, 1e9)
    for c in ev:
        dist = np.minimum(dist, np.where(k < c, c - HOLD[0] - k, k - c - HOLD[1]))
    w = np.clip(dist / RAMP, 0, 1)[:, None]                               # [T+1, 1] 0 = exact re-timed pose
    arm = rt + w * (sg - rt)                                              # [T+1, 12]

    st, ac_ = q[s:e + 1].copy(), a[s:e + 1].copy()                        # [L, 14] as recorded (grippers stay)
    st[:, ARM] = arm[s:e + 1]
    ac_[:, ARM] = arm[s + 1:e + 2]                                        # action = next frame's arm pose
    state.append(st); action.append(ac_); epi.append(np.full(e - s + 1, m['episode_index']))

state, action, epi = np.concatenate(state), np.concatenate(action), np.concatenate(epi)
print('frames', len(state), 'clamped trimmed frames (ep, raw frame, arm speed rad/s there):', clamped)
np.savez(OUT, state=state.astype(np.float32), action=action.astype(np.float32), episode_index=epi)
print('SAVED', OUT)
