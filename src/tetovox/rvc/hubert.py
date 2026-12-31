"""HuBERT / ContentVec feature extractor in MLX (RVC v2 embedder)."""

from __future__ import annotations

import json

import mlx.core as mx
import mlx.nn as nn


class GroupNormConvLayer(nn.Module):
    def __init__(self, in_dim, out_dim, kernel, stride):
        super().__init__()
        self.conv = nn.Conv1d(in_dim, out_dim, kernel, stride=stride, bias=False)
        self.layer_norm = nn.GroupNorm(out_dim, out_dim)
        self.activation = nn.gelu

    def __call__(self, x):
        return self.activation(self.layer_norm(self.conv(x)))


class NoLayerNormConvLayer(nn.Module):
    def __init__(self, in_dim, out_dim, kernel, stride):
        super().__init__()
        self.conv = nn.Conv1d(in_dim, out_dim, kernel, stride=stride, bias=False)
        self.activation = nn.gelu

    def __call__(self, x):
        return self.activation(self.conv(x))


class FeatureEncoder(nn.Module):
    def __init__(self, conv_dim, conv_kernel, conv_stride):
        super().__init__()
        self.conv_layers = []
        for i, (k, s) in enumerate(zip(conv_kernel, conv_stride)):
            in_dim = 1 if i == 0 else conv_dim[i - 1]
            if i == 0:
                self.conv_layers.append(GroupNormConvLayer(in_dim, conv_dim[i], k, s))
            else:
                self.conv_layers.append(NoLayerNormConvLayer(in_dim, conv_dim[i], k, s))

    def __call__(self, x):
        for layer in self.conv_layers:
            x = layer(x)
        return x


class FeatureProjection(nn.Module):
    def __init__(self, conv_dim, hidden_size, eps):
        super().__init__()
        self.layer_norm = nn.LayerNorm(conv_dim, eps=eps)
        self.projection = nn.Linear(conv_dim, hidden_size)

    def __call__(self, x):
        return self.projection(self.layer_norm(x))


class PositionalConvEmbedding(nn.Module):
    def __init__(self, hidden_size, kernel, groups):
        super().__init__()
        self.conv = nn.Conv1d(hidden_size, hidden_size, kernel, padding=kernel // 2, groups=groups)
        self.num_pad_remove = 1 if kernel % 2 == 0 else 0
        self.activation = nn.gelu

    def __call__(self, x):
        x = self.conv(x)
        if self.num_pad_remove:
            x = x[:, : -self.num_pad_remove, :]
        return self.activation(x)


class Attention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def __call__(self, x, mask=None):
        b, t, _ = x.shape
        q = self.q_proj(x).reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scaling
        if mask is not None:
            scores = scores + mask
        attn = mx.softmax(scores, axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(b, t, self.embed_dim)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.intermediate_dense = nn.Linear(hidden_size, intermediate_size)
        self.activation_fn = nn.gelu
        self.output_dense = nn.Linear(intermediate_size, hidden_size)

    def __call__(self, x):
        return self.output_dense(self.activation_fn(self.intermediate_dense(x)))


class EncoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = Attention(cfg["hidden_size"], cfg["num_attention_heads"])
        self.layer_norm = nn.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"])
        self.feed_forward = FeedForward(cfg["hidden_size"], cfg["intermediate_size"])
        self.final_layer_norm = nn.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"])

    def __call__(self, x, mask=None):
        residual = x
        x = residual + self.attention(x, mask)
        x = self.layer_norm(x)
        x = x + self.feed_forward(x)
        return self.final_layer_norm(x)


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pos_conv_embed = PositionalConvEmbedding(
            cfg["hidden_size"],
            cfg["num_conv_pos_embeddings"],
            cfg["num_conv_pos_embedding_groups"],
        )
        self.layer_norm = nn.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"])
        self.layers = [EncoderLayer(cfg) for _ in range(cfg["num_hidden_layers"])]

    def __call__(self, x, mask=None):
        x = x + self.pos_conv_embed(x)
        x = self.layer_norm(x)
        for layer in self.layers:
            x = layer(x, mask)
        return x


class HuBERT(nn.Module):
    """Returns the final hidden state (768-D for RVC v2)."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.feature_extractor = FeatureEncoder(
            config["conv_dim"], config["conv_kernel"], config["conv_stride"]
        )
        self.feature_projection = FeatureProjection(
            config["conv_dim"][-1], config["hidden_size"], config["layer_norm_eps"]
        )
        self.encoder = Encoder(config)

    @classmethod
    def from_safetensors(cls, path) -> "HuBERT":
        from .weights import load_safetensors

        weights, meta = load_safetensors(path)
        config = json.loads(meta["config"])
        model = cls(config)
        model.load_weights(list(weights.items()), strict=False)
        return model

    def __call__(self, audio: mx.array, mask: mx.array | None = None) -> mx.array:
        """audio: (B, T) float samples in [-1, 1] at 16 kHz."""
        x = audio[..., None]
        x = self.feature_extractor(x)
        x = self.feature_projection(x)
        return self.encoder(x, mask)
