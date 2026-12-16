#!/bin/bash
# raw data from the Hugging Face Hub
# usage: bash download.sh RAW_DIR
set -e
RAW=$1
hf download HomaSim/aloha-pick-place --repo-type dataset --include "pick_place_green_beans/*" --local-dir $RAW/HomaSim-aloha-pick-place
hf download HomaSim/aloha-pick-place --repo-type dataset --include "fold_green_shirt/*" --local-dir $RAW/HomaSim-aloha-pick-place
hf download PEILAB-PhysAI/RTC-Anything --repo-type dataset --include "clothes_folding/*" --local-dir $RAW/RTC-Anything
