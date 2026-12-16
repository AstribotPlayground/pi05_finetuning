from torch import Tensor

from lerobot.policies.pi05.modeling_pi05 import (
    PI05Policy,
    _reduce_training_rtc_loss,
    _sample_training_rtc_prefix_mask,
)
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict]:
    """Run the batch through the model and compute the loss for training.

    Args:
        batch: Training batch containing observations and actions.
        reduction: How to reduce the loss. Options:
            - "mean": Return scalar mean loss (default, backward compatible)
            - "none": Return per-sample losses of shape (batch_size,) for RA-BC weighting
    """
    # Prepare inputs
    images, img_masks = self._preprocess_images(batch)
    states, state_masks = self._prepare_memory_states(batch)
    tokens, masks = batch[f"{OBS_LANGUAGE_TOKENS}"], batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]

    actions = self.prepare_action(batch)

    noise = self.model.sample_noise(actions.shape, actions.device)
    time = self.model.sample_time(actions.shape[0], actions.device)
    prefix_mask = _sample_training_rtc_prefix_mask(
        actions.shape[0],
        actions.shape[1],
        self.config.rtc_training_max_delay,
        actions.device,
    )

    # Compute loss (no separate state needed for PI05)
    losses = self.model.forward(
        images,
        img_masks,
        tokens,
        masks,
        actions,
        noise,
        time,
        prefix_mask=prefix_mask,
        states=states,
        state_masks=state_masks,
    )

    # Truncate losses to actual action dimensions
    if self.config.output_features is None:
        raise ValueError("output_features must be set (validate_features) before computing the loss")
    original_action_dim = self.config.output_features[ACTION].shape[0]
    losses = losses[:, :, :original_action_dim]

    action_is_pad = batch.get("action_is_pad")  # [B, 50]
    if action_is_pad is not None:
        losses = losses * ~action_is_pad[..., None]  # [B, 50, 14]

    if prefix_mask is None:
        loss_per_dim = losses.mean(dim=(0, 1))
    else:
        postfix_mask = (~prefix_mask).unsqueeze(-1).expand_as(losses)
        loss_per_dim = (losses * postfix_mask).sum(dim=(0, 1)) / postfix_mask.sum(dim=(0, 1)).clamp(min=1)
    loss_dict = {"loss_per_dim": loss_per_dim.detach().cpu().numpy().tolist()}

    if reduction == "none":
        per_sample_loss = _reduce_training_rtc_loss(losses, prefix_mask, reduction="none")
        loss_dict["loss"] = per_sample_loss.mean().item()
        return per_sample_loss, loss_dict

    loss = _reduce_training_rtc_loss(losses, prefix_mask, reduction="mean")
    loss_dict["loss"] = loss.item()
    return loss, loss_dict


PI05Policy.forward = forward
