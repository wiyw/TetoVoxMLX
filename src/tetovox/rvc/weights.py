"""Helpers for loading converted safetensors into MLX modules."""

from __future__ import annotations

import mlx.core as mx

from ..logs import get_logger


def load_safetensors(path) -> tuple[dict, dict]:
    """Return (weights, metadata) from a safetensors file."""
    weights, metadata = mx.load(str(path), return_metadata=True)
    return weights, metadata


def load_into(module, path, dtype=None) -> dict:
    """Load weights into an MLX module, reporting key mismatches."""
    weights, metadata = load_safetensors(path)
    if dtype is not None:
        weights = {k: v.astype(dtype) for k, v in weights.items()}
    from mlx.utils import tree_flatten

    expected = set(dict(tree_flatten(module.parameters())).keys())
    received = set(weights)
    missing = sorted(expected - received)
    unexpected = sorted(received - expected)
    if missing or unexpected:
        get_logger().warning(
            "weight mismatch for %s: %d missing, %d unexpected (e.g. %s / %s)",
            path,
            len(missing),
            len(unexpected),
            missing[:3],
            unexpected[:3],
        )
    module.load_weights(list(weights.items()), strict=False)
    return metadata
