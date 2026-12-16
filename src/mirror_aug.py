"""Mirror augmentation for the mix run, and its entry point (train.py unchanged, its dataset gets wrapped).
With probability P a dataset item becomes its mirror image across the plane between the arms:
- all 3 images flipped left-right, left and right wrist cameras swapped
- observation.state [14] and every action step [50, 14] through mirror_q: arms swapped, joint signs S, grippers unchanged
- action_is_pad, task and the rest unchanged
It runs on the raw item, before the relative-actions and normalization steps (both are linear in the mirror).
usage: torchrun ... mirror_aug.py <the same arguments as train.py>
"""
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset

P = 0.3
S = torch.tensor([-1.0, 1, 1, -1, 1, -1])                                # joint signs, checked with forward kinematics in sim
HIGH, LEFT, RIGHT = "observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"


def mirror_q(x):                                                         # [..., 14] -> [..., 14]
    return torch.cat([S * x[..., 7:13], x[..., 13:14], S * x[..., 0:6], x[..., 6:7]], -1)


def mirror_item(item):
    out = dict(item)
    out[HIGH] = item[HIGH].flip(-1)                                      # [C, H, W] flip along W
    out[LEFT], out[RIGHT] = item[RIGHT].flip(-1), item[LEFT].flip(-1)
    out["observation.state"] = mirror_q(item["observation.state"])     # [14]
    out["action"] = mirror_q(item["action"])                           # [50, 14]
    return out


class MirrorLeRobotDataset(LeRobotDataset):                              # same object, item access mirrored
    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        return mirror_item(item) if torch.rand(()) < P else item

    def __getitems__(self, indices):                                     # the DataLoader fetches batches through this one
        return [mirror_item(it) if torch.rand(()) < P else it for it in super().__getitems__(indices)]


if __name__ == "__main__":
    import mirror_aug                                                    # the class by its module name, so DataLoader workers can unpickle it
    import train

    make = train.make_train_eval_datasets

    def make_mirrored(cfg):
        dataset, eval_dataset = make(cfg)
        assert type(dataset) is LeRobotDataset, type(dataset)
        dataset.__class__ = mirror_aug.MirrorLeRobotDataset
        print(f"mirror augmentation on: p = {mirror_aug.P}, signs {mirror_aug.S.tolist()}", flush=True)
        return dataset, eval_dataset

    train.make_train_eval_datasets = make_mirrored
    train.main()
