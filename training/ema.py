
"""
EMA utilities for Audio-JEPA.

The target encoder is updated using an exponential moving average
of the context encoder.

Target encoder:
    - does not receive gradients
    - is initialized from the context encoder
    - is updated using EMA after each optimizer step
"""

from __future__ import annotations

import torch
import torch.nn as nn


@torch.no_grad()
def copy_encoder_to_target(
    target_encoder: nn.Module,
    context_encoder: nn.Module,
) -> None:
    """
    Copy the context encoder weights into the target encoder.

    This function handles the fact that AudioJEPATargetEncoder
    contains the actual encoder inside the `.encoder` attribute.
    """

    # AudioJEPATargetEncoder wraps AudioJEPAEncoder as:
    #
    #     target_encoder.encoder
    #
    # while the context encoder itself is:
    #
    #     context_encoder

    if hasattr(target_encoder, "encoder"):
        target_encoder.encoder.load_state_dict(
            context_encoder.state_dict()
        )
    else:
        target_encoder.load_state_dict(
            context_encoder.state_dict()
        )


@torch.no_grad()
def update_ema(
    target_encoder: nn.Module,
    context_encoder: nn.Module,
    decay: float = 0.996,
) -> None:
    """
    Update target encoder using exponential moving average.

    Formula:

        target = decay * target
               + (1 - decay) * context

    Parameters
    ----------
    target_encoder:
        EMA target encoder.

    context_encoder:
        Trainable context encoder.

    decay:
        EMA decay factor.
        Typical values are close to 1, such as 0.996.
    """

    if not 0.0 <= decay < 1.0:
        raise ValueError(
            f"EMA decay must be in [0, 1). Got {decay}."
        )

    # Get the actual encoder inside the target wrapper.
    if hasattr(target_encoder, "encoder"):
        target_model = target_encoder.encoder
    else:
        target_model = target_encoder

    target_params = dict(target_model.named_parameters())
    context_params = dict(context_encoder.named_parameters())

    if target_params.keys() != context_params.keys():
        raise RuntimeError(
            "Context and target encoder parameters do not match.\n"
            f"Context-only keys: "
            f"{set(context_params) - set(target_params)}\n"
            f"Target-only keys: "
            f"{set(target_params) - set(context_params)}"
        )

    for name, target_param in target_params.items():
        context_param = context_params[name]

        target_param.mul_(decay)
        target_param.add_(
            context_param,
            alpha=1.0 - decay,
        )


def freeze_encoder(
    encoder: nn.Module,
) -> None:
    """
    Freeze all parameters of an encoder.

    Used for the JEPA target encoder so that gradients do not
    flow through the target branch.
    """

    for parameter in encoder.parameters():
        parameter.requires_grad = False
