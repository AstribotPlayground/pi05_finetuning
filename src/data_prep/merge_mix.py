"""Shards -> PROCESSED_DIR/{fold_green_shirt_rt, rtc_clothes_30hz}, then MIX_ROOT = aloha_green_beans_rt +
fold_green_shirt_rt + rtc_clothes_30hz (LeRobot aggregate_datasets, episodes kept in this order). Writes meta/source_map.json for each.
PROCESSED_DIR must already hold aloha_green_beans_rt.
usage: python merge_mix.py SHARDS_DIR N_SHIRT_SHARDS N_RTC_SHARDS PROCESSED_DIR MIX_ROOT
"""
import json
import sys
from pathlib import Path

from lerobot.datasets.aggregate import aggregate_datasets

SH, NS, NR = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
P, MIX = Path(sys.argv[4]), Path(sys.argv[5])
for name, prefix, n in (("fold_green_shirt_rt", "shirt", NS), ("rtc_clothes_30hz", "rtc", NR)):
    roots = [SH / f"{prefix}_s{i}" for i in range(n)]
    aggregate_datasets(repo_ids=[f"local/{name}_s{i}" for i in range(n)], aggr_repo_id=f"local/{name}", roots=roots, aggr_root=P / name)
    episodes = [dict(episode_index=k, **s) for k, s in enumerate(s for r in roots for s in json.load(open(r / "meta" / "shard_source.json")))]
    json.dump(dict(episodes=episodes), open(P / name / "meta" / "source_map.json", "w"), indent=1)
    print(f"MERGED {name}: {len(episodes)} episodes, {sum(e['length'] for e in episodes)} frames", flush=True)

parts = ["aloha_green_beans_rt", "fold_green_shirt_rt", "rtc_clothes_30hz"]
aggregate_datasets(repo_ids=[f"local/{p}" for p in parts], aggr_repo_id="local/mix_v1", roots=[P / p for p in parts], aggr_root=MIX)
episodes = []
for p in parts:
    for e in json.load(open(P / p / "meta" / "source_map.json"))["episodes"]:
        episodes.append(dict(episode_index=len(episodes), dataset=p, dataset_episode=e["episode_index"]))
json.dump(dict(parts=parts, episodes=episodes), open(MIX / "meta" / "source_map.json", "w"), indent=1)
print(f"MERGED mix_v1: {len(episodes)} episodes", flush=True)
