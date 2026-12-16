"""Mirror-consistent normalization stats for mix_v1, from ALL data, written into meta/stats.json (state and action only).
observation.state: every frame. action: anchor-relative like LeRobot's relative-actions step (joints action[t+k] - state[t],
grippers absolute) for every anchor t and every step k < 50 inside the episode (the steps the loss sees).
One set for both arms: stats of the pooled values {left_k, S_k * right_k}; the right arm gets them through S
(S_k = -1: mean -> -mean, min <-> -max, q01 <-> -q99, q10 <-> -q90, q50 -> -q50). Grippers: pooled {left, right}.
usage: python mix_stats.py DATASET_ROOT
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

ROOT = sys.argv[1]
CHUNK = 50
S = np.array([-1.0, 1, 1, -1, 1, -1])
JOINTS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
Q = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
FLIP = {"min": "max", "max": "min", "q01": "q99", "q10": "q90", "q50": "q50", "q90": "q10", "q99": "q01"}

df = pd.concat([pd.read_parquet(f, columns=["observation.state", "action", "episode_index", "index"]) for f in sorted(glob.glob(f"{ROOT}/data/chunk-*/file-*.parquet"))])
df = df.sort_values("index")
state, action = np.stack(df["observation.state"].to_numpy()), np.stack(df["action"].to_numpy())   # [N, 14] float32
ep = df["episode_index"].to_numpy()
assert np.array_equal(df["index"].to_numpy(), np.arange(len(df)))
last = pd.Series(np.arange(len(ep))).groupby(ep).transform("max").to_numpy()   # [N] last frame of each frame's episode
rel = []
for k in range(CHUNK):
    t = np.where(np.arange(len(ep)) + k <= last)[0]                      # anchors whose step k is inside the episode
    r = action[t + k].astype(np.float64)                                 # [n, 14]
    r[:, JOINTS] -= state[t][:, JOINTS]
    rel.append(r)
rel = np.concatenate(rel)                                                # [n_steps, 14]
print(f"frames {len(state)}, episodes {len(np.unique(ep))}, relative action steps {len(rel)}", flush=True)


def stats(x):                                                            # [n] -> dict of floats
    out = dict(min=x.min(), max=x.max(), mean=x.mean(), std=x.std(), **{k: np.quantile(x, q) for k, q in Q.items()})
    return {k: float(v) for k, v in out.items()}


def symmetric(v):                                                        # [n, 14] -> per-dim lists, mirror-consistent
    out = {k: [0.0] * 14 for k in ["min", "max", "mean", "std", *Q]}
    for j in range(6):
        s = stats(np.concatenate([v[:, j], S[j] * v[:, 7 + j]]))
        for k in out:
            out[k][j] = s[k]
            if S[j] > 0 or k == "std":
                out[k][7 + j] = s[k]
            elif k == "mean":
                out[k][7 + j] = -s["mean"]
            else:
                out[k][7 + j] = -s[FLIP[k]]
    g = stats(np.concatenate([v[:, 6], v[:, 13]]))
    for k in out:
        out[k][6] = out[k][13] = g[k]
    return out


st = json.load(open(f"{ROOT}/meta/stats.json"))
for key, v in (("observation.state", state.astype(np.float64)), ("action", rel)):
    new = symmetric(v)
    new["count"] = [len(v)]
    st[key] = new
    print(key, "q01", np.round(new["q01"], 4).tolist())
    print(key, "q99", np.round(new["q99"], 4).tolist())
json.dump(st, open(f"{ROOT}/meta/stats.json", "w"), indent=4)
print("MIX_STATS_DONE")
