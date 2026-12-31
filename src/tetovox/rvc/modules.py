"""MLX port of the RVC flow/decoder building blocks (channels-last)."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from . import commons

LRELU_SLOPE = 0.1


class LayerNorm(nn.Module):
    """LayerNorm over the channel (last) dimension."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = mx.ones((channels,))
        self.beta = mx.zeros((channels,))

    def __call__(self, x: mx.array) -> mx.array:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return (x - mean) / mx.sqrt(var + self.eps) * self.gamma + self.beta


class DDSConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int, n_layers: int, p_dropout: float = 0.0):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.n_layers = n_layers
        self.convs_sep = []
        self.convs_1x1 = []
        self.norms_1 = []
        self.norms_2 = []
        for i in range(n_layers):
            dilation = kernel_size**i
            padding = (kernel_size * dilation - dilation) // 2
            self.convs_sep.append(
                nn.Conv1d(channels, channels, kernel_size, groups=channels, dilation=dilation, padding=padding)
            )
            self.convs_1x1.append(nn.Conv1d(channels, channels, 1))
            self.norms_1.append(LayerNorm(channels))
            self.norms_2.append(LayerNorm(channels))

    def __call__(self, x: mx.array, x_mask: mx.array, g: mx.array | None = None) -> mx.array:
        if g is not None:
            x = x + g
        for i in range(self.n_layers):
            y = self.convs_sep[i](x * x_mask)
            y = self.norms_1[i](y)
            y = nn.gelu(y)
            y = self.convs_1x1[i](y)
            y = self.norms_2[i](y)
            y = nn.gelu(y)
            x = x + y
        return x * x_mask


class WN(nn.Module):
    """WaveNet-ish dilated convolution stack used by the flow."""

    def __init__(
        self,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
        p_dropout: float = 0,
    ):
        super().__init__()
        assert kernel_size % 2 == 1
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.n_layers = n_layers
        self.gin_channels = gin_channels

        self.in_layers = []
        self.res_skip_layers = []
        if gin_channels != 0:
            self.cond_layer = nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1)

        for i in range(n_layers):
            dilation = dilation_rate**i
            padding = int((kernel_size * dilation - dilation) / 2)
            self.in_layers.append(
                nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size, dilation=dilation, padding=padding)
            )
            res_skip_channels = 2 * hidden_channels if i < n_layers - 1 else hidden_channels
            self.res_skip_layers.append(nn.Conv1d(hidden_channels, res_skip_channels, 1))

    def __call__(self, x: mx.array, x_mask: mx.array, g: mx.array | None = None) -> mx.array:
        output = mx.zeros_like(x)
        if g is not None:
            g = self.cond_layer(g)
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g is not None:
                off = i * 2 * self.hidden_channels
                g_l = g[..., off : off + 2 * self.hidden_channels]
            else:
                g_l = mx.zeros_like(x_in)
            acts = commons.fused_add_tanh_sigmoid_multiply(x_in, g_l, self.hidden_channels)
            res_skip_acts = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                res_acts = res_skip_acts[..., : self.hidden_channels]
                x = (x + res_acts) * x_mask
                output = output + res_skip_acts[..., self.hidden_channels :]
            else:
                output = output + res_skip_acts
        return output * x_mask


class ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3, 5)):
        super().__init__()
        self.convs1 = [
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                dilation=d,
                padding=commons.get_padding(kernel_size, d),
            )
            for d in dilation
        ]
        self.convs2 = [
            nn.Conv1d(channels, channels, kernel_size, dilation=1, padding=commons.get_padding(kernel_size, 1))
            for _ in dilation
        ]

    def __call__(self, x: mx.array, x_mask: mx.array | None = None) -> mx.array:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = nn.leaky_relu(x, LRELU_SLOPE)
            if x_mask is not None:
                xt = xt * x_mask
            xt = c1(xt)
            xt = nn.leaky_relu(xt, LRELU_SLOPE)
            if x_mask is not None:
                xt = xt * x_mask
            xt = c2(xt)
            x = xt + x
        if x_mask is not None:
            x = x * x_mask
        return x


class ResBlock2(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3)):
        super().__init__()
        self.convs = [
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                dilation=d,
                padding=commons.get_padding(kernel_size, d),
            )
            for d in dilation
        ]

    def __call__(self, x: mx.array, x_mask: mx.array | None = None) -> mx.array:
        for c in self.convs:
            xt = nn.leaky_relu(x, LRELU_SLOPE)
            if x_mask is not None:
                xt = xt * x_mask
            xt = c(xt)
            x = xt + x
        if x_mask is not None:
            x = x * x_mask
        return x


class Log(nn.Module):
    def __call__(self, x, x_mask, g=None, reverse=False):
        if not reverse:
            y = mx.log(mx.maximum(x, 1e-5)) * x_mask
            return y, -mx.sum(y, axis=(1, 2))
        return mx.exp(x) * x_mask, None


class Flip(nn.Module):
    def __call__(self, x, x_mask, g=None, reverse=False):
        return mx.flip(x, axis=-1), None


class ElementwiseAffine(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.m = mx.zeros((channels,))
        self.logs = mx.zeros((channels,))

    def __call__(self, x, x_mask, reverse=False, **kwargs):
        if not reverse:
            return (self.m + mx.exp(self.logs) * x) * x_mask, None
        return (x - self.m) * mx.exp(-self.logs) * x_mask, None


class ResidualCouplingLayer(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        p_dropout: float = 0,
        gin_channels: int = 0,
        mean_only: bool = False,
    ):
        super().__init__()
        assert channels % 2 == 0
        self.half_channels = channels // 2
        self.mean_only = mean_only
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = WN(
            hidden_channels,
            kernel_size,
            dilation_rate,
            n_layers,
            gin_channels=gin_channels,
        )
        self.post = nn.Conv1d(hidden_channels, self.half_channels * (2 - mean_only), 1)

    def __call__(self, x, x_mask, g=None, reverse=False):
        x0, x1 = mx.split(x, [self.half_channels], axis=-1)
        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask, g=g)
        stats = self.post(h) * x_mask
        if not self.mean_only:
            m, logs = mx.split(stats, [self.half_channels], axis=-1)
        else:
            m = stats
            logs = mx.zeros_like(m)
        if not reverse:
            x1 = m + x1 * mx.exp(logs) * x_mask
            x = mx.concatenate([x0, x1], axis=-1)
            return x, mx.sum(logs, axis=(1, 2))
        x1 = (x1 - m) * mx.exp(-logs) * x_mask
        return mx.concatenate([x0, x1], axis=-1), None


class ResidualCouplingBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        n_flows: int = 4,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.flows = []
        for _ in range(n_flows):
            self.flows.append(
                ResidualCouplingLayer(
                    channels,
                    hidden_channels,
                    kernel_size,
                    dilation_rate,
                    n_layers,
                    gin_channels=gin_channels,
                    mean_only=True,
                )
            )
            self.flows.append(Flip())

    def __call__(self, x, x_mask, g=None, reverse=False):
        flows = self.flows[::-1] if reverse else self.flows
        for flow in flows:
            x, _ = flow(x, x_mask, g=g, reverse=reverse)
        return x


class ConvFlow(nn.Module):
    """Monotonic rational-quadratic flow (kept for v1-style checkpoints)."""

    def __init__(self, in_channels, filter_channels, kernel_size, n_layers, num_bins=10, tail_bound=5.0):
        super().__init__()
        self.in_channels = in_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.n_layers = n_layers
        self.num_bins = num_bins
        self.tail_bound = tail_bound
        self.half_channels = in_channels // 2
        self.pre = nn.Conv1d(self.half_channels, filter_channels, 1)
        self.convs = DDSConv(filter_channels, kernel_size, n_layers, p_dropout=0.0)
        self.proj = nn.Conv1d(filter_channels, self.half_channels * (num_bins * 3 - 1), 1)

    def __call__(self, x, x_mask, g=None, reverse=False):
        from .transforms import piecewise_rational_quadratic_transform

        x0, x1 = mx.split(x, [self.half_channels], axis=-1)
        h = self.pre(x0)
        h = self.convs(h, x_mask, g=g)
        h = self.proj(h) * x_mask
        b, t, c = x0.shape
        h = h.reshape(b, t, c, -1)
        unnormalized_widths = h[..., : self.num_bins] / math.sqrt(self.filter_channels)
        unnormalized_heights = h[..., self.num_bins : 2 * self.num_bins] / math.sqrt(self.filter_channels)
        unnormalized_derivatives = h[..., 2 * self.num_bins :]
        x1, logabsdet = piecewise_rational_quadratic_transform(
            x1,
            unnormalized_widths,
            unnormalized_heights,
            unnormalized_derivatives,
            inverse=reverse,
            tails="linear",
            tail_bound=self.tail_bound,
        )
        return mx.concatenate([x0, x1], axis=-1) * x_mask, mx.sum(logabsdet * x_mask, axis=(1, 2))
