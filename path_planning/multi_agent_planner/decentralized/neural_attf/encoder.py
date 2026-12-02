"""The Neural STA* guidance network of Neural-ATTF (a U-Net with a VGG-16-BN backbone, as in the original
repository's ``Simulation/encoder.py``), and loading it from a training checkpoint.

The network takes a 2-channel image (the free-space maze, and one start and one goal pixel) and returns a
per-cell cost map in ``[0, 1]`` that the grid A* adds to its f-score (see ``a_star.py``). Needs ``torch``
and ``segmentation-models-pytorch``.
"""
from __future__ import annotations

import re


def build_unet(input_dim: int = 2, encoder_depth: int = 4, const: float | None = None):
    """The original ``Unet(input_dim)``: ``smp.Unet`` (vgg16_bn, no pretrained weights, one class), output
    passed through a sigmoid and scaled by ``const`` (a learnable weight; None: 1)."""
    import segmentation_models_pytorch as smp
    import torch
    import torch.nn as nn

    class Unet(nn.Module):
        DECODER_CHANNELS = [256, 128, 64, 32, 16]

        def __init__(self):
            super().__init__()
            self.model = smp.Unet(encoder_name="vgg16_bn", encoder_weights=None, classes=1, in_channels=input_dim,
                                  encoder_depth=encoder_depth, decoder_channels=self.DECODER_CHANNELS[:encoder_depth])
            self.const = nn.Parameter(torch.ones(1) * const) if const is not None else 1.0

        def forward(self, x):
            return torch.sigmoid(self.model(x)) * self.const

    return Unet()


def load_encoder(ckpt_path: str, device: str | None = None):
    """The encoder of a Neural A* training checkpoint (``state_dict`` keys ``...planner.encoder.<...>``),
    in eval mode on ``device`` (default: cuda when available, else cpu)."""
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    planner = {re.split("planner.", k)[-1]: v for k, v in state.items() if "planner" in k}
    weights = {k[len("encoder."):]: v for k, v in planner.items() if k.startswith("encoder.")}
    if not weights:
        raise ValueError(f"{ckpt_path}: no planner.encoder.* weights in its state_dict")
    encoder = build_unet(2)
    encoder.load_state_dict(weights)
    return encoder.eval().to(device), device
