# xiaomi_aloha

Fine-tuning pi0.5 (`lerobot/pi05_base`) for our two-arm ALOHA-style robot. One model does two tasks:
picking up the green beans can and putting it in the bowl, and folding a cloth.

## Data

| part | source | episodes | frames (30 Hz) |
|---|---|---|---|
| green beans | our robot, `HomaSim/aloha-pick-place` | 200 | 64,423 |
| shirt folding | our robot, `HomaSim/aloha-pick-place` | 21 | 53,691 |
| clothes folding | other ALOHA robot, `PEILAB-PhysAI/RTC-Anything` | 600 | 412,477 |

All three are merged into one LeRobot dataset, `mix_v1` (821 episodes).

What the data prep does:
- cuts the still frames at the start and end of each episode. Green beans episode 40 is dropped (someone moves
  the can by hand), and one broken camera frame in episode 140 is replaced by the frame before it
- our robot's joints are put on an even 30 Hz clock using the camera timestamps, then lightly smoothed
  (Savitzky-Golay 7/3, but not around gripper open/close). Grippers are left as recorded
- RTC-Anything is 50 Hz, so it is resampled to 30 Hz. Their gripper opens to 0.07 m and ours to 0.1 m, so it is scaled
- action = state at the next frame
- normalization stats are for relative actions (joint targets minus the current joints, grippers absolute), and both
  arms share them, so mirrored samples are normalized the same way

## Setup

```
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install "lerobot[pi,training]==0.7.0" torchcodec==0.11.1 tensorboard h5py scipy av
```

## Build the dataset

```
bash src/data_prep/download.sh data/raw
bash src/data_prep/make_green_beans.sh data/raw/HomaSim-aloha-pick-place/pick_place_green_beans data/work/green_beans data/processed
bash src/data_prep/make_mix.sh data/raw data/work/mix data/processed data/datasets/mix_v1
```

The scripts run up to 8 conversion processes at once. `data/` and `runs/` are in `.gitignore`.

## Train

```
bash src/run_train_mix.sh data/datasets/mix_v1 runs/mix_v1
```

Settings: 50k steps, bf16 with FSDP, action chunk 50, relative actions, training-time RTC with delays up to 16 steps, and mirror augmentation
(with p = 0.3 a sample is flipped left-right and the arms are swapped).

## Files

- `src/train.py`: our copy of LeRobot's training script (imports `pi05_pad_mask.py`, saves checkpoints without optimizer state)
- `src/pi05_pad_mask.py`: pi0.5 loss that ignores the padded action steps after the end of an episode
- `src/mirror_aug.py`: mirror augmentation, and the entry point for training
- `src/run_train_mix.sh`: training command
- `src/data_prep/`: everything that builds `mix_v1`; `make_green_beans.sh` and `make_mix.sh` show the order
