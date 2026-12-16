#!/bin/bash
# shirt folding + RTC-Anything clothes folding -> 30 Hz LeRobot datasets, then mix_v1 together with the green beans
# usage: bash make_mix.sh RAW_DIR WORK_DIR PROCESSED_DIR MIX_ROOT
#   RAW_DIR        what download.sh wrote
#   WORK_DIR       scratch: staged shirt episodes, shards
#   PROCESSED_DIR  must already hold aloha_green_beans_rt (make_green_beans.sh)
#   MIX_ROOT       the final dataset
set -e
D=$(dirname "$0")
RAW=$1
W=$2
P=$3
MIX=$4
mkdir -p $W

python $D/stage_shirt.py $RAW/HomaSim-aloha-pick-place/fold_green_shirt $W/shirt_stage

pids=()
for i in 0 1; do python $D/build_shirt.py $W/shirt_stage $W/shirt_s$i $i 2 & pids+=($!); done
for i in 0 1 2 3 4 5; do python $D/build_rtc.py $RAW/RTC-Anything/clothes_folding $W/rtc_s$i $i 6 & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done

python $D/merge_mix.py $W 2 6 $P $MIX
python $D/mix_stats.py $MIX
