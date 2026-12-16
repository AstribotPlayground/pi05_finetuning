import json
import sys
from pathlib import Path

from lerobot.datasets.aggregate import aggregate_datasets

# joins the green beans shards in shard order and writes meta/source_map.json (dataset episode -> raw file and frames)
# usage: python merge.py SHARDS_DIR OUT_ROOT NUM_SHARDS RAW_DIR TRIM_JSON
SHARDS = Path(sys.argv[1])
ROOT = Path(sys.argv[2])
NUM_SHARDS = int(sys.argv[3])
RAW = Path(sys.argv[4])
TRIM = Path(sys.argv[5])

roots = [SHARDS / f"s{i}" for i in range(NUM_SHARDS)]
aggregate_datasets(
    repo_ids=[f"local/aloha_green_beans_s{i}" for i in range(NUM_SHARDS)],
    aggr_repo_id="local/aloha_green_beans",
    roots=roots,
    aggr_root=ROOT,
)

episodes = []
for root in roots:
    for s in json.load(open(root / "meta" / "shard_source.json")):
        episodes.append(dict(episode_index=len(episodes), **s))
side = dict(
    raw_dir=str(RAW),
    raw_dataset="HomaSim/aloha-pick-place @ f7d322da",
    trim_file=str(TRIM),
    dropped_source_episodes=[40],
    replaced_images=[dict(source_episode=140, camera="cam_high", raw_frame=289, image_from_raw_frame=288)],
    note="frame k of episode_index i = raw frame start+k of source_file; frames start..end inclusive are kept",
    episodes=episodes,
)
json.dump(side, open(ROOT / "meta" / "source_map.json", "w"), indent=1)
print(f"MERGED {len(episodes)} episodes, {sum(e['length'] for e in episodes)} frames into {ROOT}", flush=True)
