"""MLX port of RVC's relative-window transformer encoder (channels-last)."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from . import commons, modules


class MultiHeadAttention(nn.Module):
    def __init__(self, channels, out_channels, n_heads, p_dropout=0.0, window_size=None, heads_share=True):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.window_size = window_size
        self.heads_share = heads_share
        self.k_channels = channels // n_heads
        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        if window_size is not None:
            n_heads_rel = 1 if heads_share else n_heads
            rel_stddev = self.k_channels**-0.5
            self.emb_rel_k = mx.random.normal((n_heads_rel, window_size * 2 + 1, self.k_channels)) * rel_stddev
            self.emb_rel_v = mx.random.normal((n_heads_rel, window_size * 2 + 1, self.k_channels)) * rel_stddev

    def __call__(self, x, c, attn_mask=None):
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)
        x, _ = self.attention(q, k, v, mask=attn_mask)
        return self.conv_o(x)

    def attention(self, query, key, value, mask=None):
        b, t_s, _ = key.shape
        t_t = query.shape[1]
        query = query.reshape(b, t_t, self.n_heads, self.k_channels).transpose(0, 2, 1, 3)
        key = key.reshape(b, t_s, self.n_heads, self.k_channels).transpose(0, 2, 1, 3)
        value = value.reshape(b, t_s, self.n_heads, self.k_channels).transpose(0, 2, 1, 3)

        scale = math.sqrt(self.k_channels)
        scores = (query / scale) @ key.transpose(0, 1, 3, 2)
        if self.window_size is not None:
            key_rel = self._get_relative_embeddings(self.emb_rel_k, t_s)
            rel_logits = self._matmul_with_relative_keys(query / scale, key_rel)
            scores = scores + self._relative_position_to_absolute_position(rel_logits)
        if mask is not None:
            scores = mx.where(mask == 0, mx.array(-1e4, dtype=scores.dtype), scores)
        p_attn = mx.softmax(scores, axis=-1)
        output = p_attn @ value
        if self.window_size is not None:
            relative_weights = self._absolute_position_to_relative_position(p_attn)
            value_rel = self._get_relative_embeddings(self.emb_rel_v, t_s)
            output = output + self._matmul_with_relative_values(relative_weights, value_rel)
        output = output.transpose(0, 2, 1, 3).reshape(b, t_t, self.n_heads * self.k_channels)
        return output, p_attn

    @staticmethod
    def _matmul_with_relative_keys(x, y):
        return x @ y.transpose(0, 2, 1)

    @staticmethod
    def _matmul_with_relative_values(x, y):
        return x @ y

    def _get_relative_embeddings(self, relative_embeddings, length):
        w = self.window_size
        pad_length = max(length - (w + 1), 0)
        slice_start = max((w + 1) - length, 0)
        slice_end = slice_start + 2 * length - 1
        if pad_length > 0:
            relative_embeddings = mx.pad(
                relative_embeddings, [(0, 0), (pad_length, pad_length), (0, 0)]
            )
        return relative_embeddings[:, slice_start:slice_end]

    @staticmethod
    def _relative_position_to_absolute_position(x):
        batch, heads, length, _ = x.shape
        x = mx.pad(x, [(0, 0), (0, 0), (0, 0), (0, 1)])
        x_flat = x.reshape(batch, heads, length * 2 * length)
        x_flat = mx.pad(x_flat, [(0, 0), (0, 0), (0, int(length) - 1)])
        x_final = x_flat.reshape(batch, heads, length + 1, 2 * length - 1)
        return x_final[:, :, :length, length - 1 :]

    @staticmethod
    def _absolute_position_to_relative_position(x):
        batch, heads, length, _ = x.shape
        x = mx.pad(x, [(0, 0), (0, 0), (0, 0), (0, int(length) - 1)])
        x_flat = x.reshape(batch, heads, int(length**2) + int(length * (length - 1)))
        x_flat = mx.pad(x_flat, [(0, 0), (0, 0), (int(length), 0)])
        x_final = x_flat.reshape(batch, heads, length, 2 * length)[:, :, :, 1:]
        return x_final


class FFN(nn.Module):
    def __init__(self, in_channels, out_channels, filter_channels, kernel_size, p_dropout=0.0, activation=None, causal=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.causal = causal
        self.is_activation = activation == "gelu"
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size)

    def _padding(self, x):
        if self.kernel_size == 1:
            return x
        if self.causal:
            return mx.pad(x, [(0, 0), (self.kernel_size - 1, 0), (0, 0)])
        pad_l = (self.kernel_size - 1) // 2
        pad_r = self.kernel_size // 2
        return mx.pad(x, [(0, 0), (pad_l, pad_r), (0, 0)])

    def __call__(self, x, x_mask):
        x = self.conv_1(self._padding(x * x_mask))
        x = x * mx.sigmoid(1.702 * x) if self.is_activation else mx.maximum(x, 0)
        x = self.conv_2(self._padding(x))
        return x * x_mask


class Encoder(nn.Module):
    def __init__(self, hidden_channels, filter_channels, n_heads, n_layers, kernel_size=1, p_dropout=0.0, window_size=10):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = int(n_layers)
        self.attn_layers = []
        self.norm_layers_1 = []
        self.ffn_layers = []
        self.norm_layers_2 = []
        for _ in range(self.n_layers):
            self.attn_layers.append(
                MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout, window_size=window_size)
            )
            self.norm_layers_1.append(modules.LayerNorm(hidden_channels))
            self.ffn_layers.append(
                FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout=p_dropout)
            )
            self.norm_layers_2.append(modules.LayerNorm(hidden_channels))

    def __call__(self, x, x_mask):
        mask2 = x_mask[:, :, 0]
        attn_mask = (mask2[:, :, None] * mask2[:, None, :])[:, None, :, :]
        x = x * x_mask
        for i in range(self.n_layers):
            y = self.attn_layers[i](x, x, attn_mask)
            x = self.norm_layers_1[i](x + y)
            y = self.ffn_layers[i](x, x_mask)
            x = self.norm_layers_2[i](x + y)
        return x * x_mask
