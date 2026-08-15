"""Wake word model.

A depthwise-separable conv stack over the mel spectrogram, projected to a
sequence and passed through one self-attention block, then pooled and
classified.

One deliberate change from the first version: ``forward`` returns **logits**,
not a sigmoid. Training with ``BCEWithLogitsLoss`` on logits is numerically
stable; the old sigmoid-then-``BCELoss`` combination is not. The sigmoid is
re-attached at ONNX export time so the runtime contract (a probability in
[0, 1]) is unchanged.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from utils.audio_utils import load_config


class SeparableConv2d(nn.Module):
    """Depthwise separable convolution -- most of the accuracy at a fraction
    of the parameters, which matters for an always-on model."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size=3, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size,
            padding=padding, groups=in_channels, bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool, dropout: float):
        super().__init__()
        self.conv = SeparableConv2d(in_ch, out_ch)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU()
        self.pool = nn.MaxPool2d(pool)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.pool(self.act(self.norm(self.conv(x)))))


class WakeWordAdvanced(nn.Module):
    """Conv front-end + self-attention + pooled classifier head.

    Input:  ``(B, time, n_mels, 1)``
    Output: ``(B, 1)`` logits
    """

    POOLS = ((2, 2), (2, 2), (2, 1))

    def __init__(self, config: Optional[dict] = None, n_mels: int = 80):
        super().__init__()
        config = config or {}
        model_cfg = config.get("model", {})

        filters = list(model_cfg.get("conv_filters", [64, 128, 256]))
        attention_dim = int(model_cfg.get("attention_dim", 128))
        heads = int(model_cfg.get("attention_heads", 4))
        conv_dropout = float(model_cfg.get("conv_dropout", 0.1))
        head_dropout = float(model_cfg.get("head_dropout", 0.4))
        dense_units = int(model_cfg.get("dense_units", 128))

        self.n_mels = int(config.get("features", {}).get("n_mels", n_mels))

        blocks = []
        in_ch = 1
        for out_ch, pool in zip(filters, self.POOLS):
            blocks.append(ConvBlock(in_ch, out_ch, pool, conv_dropout))
            in_ch = out_ch
        self.blocks = nn.Sequential(*blocks)

        # Frequency axis after the pooling stack.
        freq = self.n_mels
        for _, pool_f in self.POOLS[: len(filters)]:
            freq //= pool_f
        self.freq_out = freq
        self.channels_out = in_ch

        self.proj = nn.Linear(self.channels_out * self.freq_out, attention_dim)
        self.proj_act = nn.SiLU()

        self.attention = nn.MultiheadAttention(
            embed_dim=attention_dim, num_heads=heads, dropout=0.2, batch_first=True
        )
        self.layer_norm = nn.LayerNorm(attention_dim, eps=1e-6)

        self.fc1 = nn.Linear(attention_dim, dense_units)
        self.fc1_act = nn.SiLU()
        self.final_drop = nn.Dropout(head_dropout)
        self.output = nn.Linear(dense_units, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4 and x.shape[-1] == 1:
            x = x.permute(0, 3, 1, 2)  # (B, 1, T, F)

        x = self.blocks(x)

        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        x = self.proj_act(self.proj(x))

        attn_out, _ = self.attention(x, x, x)
        x = self.layer_norm(x + attn_out)
        x = x.mean(dim=1)

        x = self.final_drop(self.fc1_act(self.fc1(x)))
        return self.output(x)  # logits


class WakeWordProbability(nn.Module):
    """Export wrapper: logits -> probability, so the runtime contract holds."""

    def __init__(self, model: WakeWordAdvanced):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x))


def build_model(config_path: str = "config.yaml") -> WakeWordAdvanced:
    return WakeWordAdvanced(load_config(config_path))


def remap_legacy_state_dict(state: dict) -> dict:
    """Translate a pre-refactor checkpoint onto the current module names.

    The first version named its blocks ``conv1``/``bn1``/``conv2``/... ; they
    are now a ``blocks`` Sequential. Without this, an already-trained
    ``best_model.pt`` could never be re-exported.
    """
    if any(k.startswith("blocks.") for k in state):
        return state

    remapped = {}
    for key, value in state.items():
        for idx in (1, 2, 3):
            if key.startswith(f"conv{idx}."):
                key = key.replace(f"conv{idx}.", f"blocks.{idx - 1}.conv.", 1)
                break
            if key.startswith(f"bn{idx}."):
                key = key.replace(f"bn{idx}.", f"blocks.{idx - 1}.norm.", 1)
                break
        remapped[key] = value
    return remapped


def load_checkpoint(model: WakeWordAdvanced, path, map_location="cpu") -> WakeWordAdvanced:
    """Load a checkpoint, tolerating the pre-refactor layer names.

    A legacy checkpoint also has a sigmoid baked into its forward pass, so its
    final layer is unchanged -- only the names differ.
    """
    state = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(remap_legacy_state_dict(state))
    return model


# Kept so existing call sites keep working; the name predates the current
# architecture, which has no recurrent layer.
build_crnn_attention_model = build_model
