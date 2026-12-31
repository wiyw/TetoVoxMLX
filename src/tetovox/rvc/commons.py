"""Small helpers shared by the MLX RVC modules (channels-last tensors)."""

from __future__ import annotations

import math

import mlx.core as mx


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def sequence_mask(length: mx.array, max_length: int | None = None) -> mx.array:
    """(B,) lengths -> (B, T, 1) boolean mask."""
    if max_length is None:
        max_length = int(length.max())
    x = mx.arange(max_length)
    return (x[None, :] < length[:, None])[:, :, None]


def fused_add_tanh_sigmoid_multiply(input_a: mx.array, input_b: mx.array, n_channels: int) -> mx.array:
    in_act = input_a + input_b
    t_act = mx.tanh(in_act[..., :n_channels])
    s_act = mx.sigmoid(in_act[..., n_channels:])
    return t_act * s_act


def split_channels(x: mx.array, sizes: list[int]) -> list[mx.array]:
    offsets = []
    total = 0
    for s in sizes[:-1]:
        total += s
        offsets.append(total)
    return mx.split(x, offsets, axis=-1)


def conv1d_padding(kernel_size: int, dilation: int = 1) -> int:
    return get_padding(kernel_size, dilation)


def sinc_scale(value: float) -> float:
    return math.sqrt(value)
