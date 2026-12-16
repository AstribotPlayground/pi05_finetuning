#!/bin/bash
# green beans: raw HDF5 -> trimmed LeRobot dataset (aloha_green_beans) -> re-timed copy (aloha_green_beans_rt)
# usage: bash make_green_beans.sh RAW_DIR WORK_DIR PROCESSED_DIR
#   RAW_DIR        episode_*.hdf5 files (HomaSim-aloha-pick-place/pick_place_green_beans)
#   WORK_DIR       scratch: trim.json, staged npz files, shards
#   PROCESSED_DIR  where the two datasets go
set -e
D=$(dirname "$0")
RAW=$1
W=$2
P=$3
mkdir -p $W/shards $P

python $D/trim.py $RAW $W/trim.json

pids=()
for i in 0 1 2 3; do python $D/stage_parallel.py $RAW $W/trim.json $W/stage $i 4 & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done

pids=()
for i in 0 1 2 3 4 5 6 7; do python $D/convert_shard.py $W/stage $W/trim.json $W/shards/s$i $i 8 & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done
python $D/merge.py $W/shards $P/aloha_green_beans 8 $RAW $W/trim.json

cp -r $P/aloha_green_beans $P/aloha_green_beans_rt
python $D/retime_build.py $RAW $P/aloha_green_beans $W/retime.npz
python $D/retime_write.py $P/aloha_green_beans $P/aloha_green_beans_rt $W/retime.npz $W/retime_check.npz
