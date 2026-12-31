"""RMVPE pitch estimator in MLX (DeepUnet + BiGRU, 16 kHz, 100 fps)."""

from __future__ import annotations

import numpy as np

import mlx.core as mx
import mlx.nn as nn

from .mel import MelSpectrogram


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm(out_channels),
            nn.ReLU(),
        ]
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)

    def __call__(self, x):
        y = x
        for layer in self.conv:
            y = layer(y)
        return y + (self.shortcut(x) if hasattr(self, "shortcut") else x)


class ResEncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size, n_blocks: int = 1):
        super().__init__()
        self.conv = [ConvBlockRes(in_channels, out_channels)]
        for _ in range(n_blocks - 1):
            self.conv.append(ConvBlockRes(out_channels, out_channels))
        self.kernel_size = kernel_size
        if kernel_size is not None:
            self.pool = nn.AvgPool2d(kernel_size)

    def __call__(self, x):
        for conv in self.conv:
            x = conv(x)
        if self.kernel_size is not None:
            return x, self.pool(x)
        return x


class Intermediate(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_inters: int, n_blocks: int):
        super().__init__()
        self.layers = [ResEncoderBlock(in_channels, out_channels, None, n_blocks)]
        for _ in range(n_inters - 1):
            self.layers.append(ResEncoderBlock(out_channels, out_channels, None, n_blocks))

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Encoder(nn.Module):
    def __init__(self, in_channels, in_size, n_encoders, kernel_size, n_blocks, out_channels=16):
        super().__init__()
        self.n_encoders = n_encoders
        self.bn = nn.BatchNorm(in_channels)
        self.layers = []
        for _ in range(n_encoders):
            self.layers.append(ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks))
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_size = in_size
        self.out_channel = out_channels

    def __call__(self, x):
        concat = []
        x = self.bn(x)
        for layer in self.layers:
            skip, x = layer(x)
            concat.append(skip)
        return x, concat


class ResDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride, n_blocks: int = 1):
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.conv1 = [
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                3,
                stride=stride,
                padding=1,
                output_padding=out_padding,
                bias=False,
            ),
            nn.BatchNorm(out_channels),
            nn.ReLU(),
        ]
        self.conv2 = [ConvBlockRes(out_channels * 2, out_channels)]
        for _ in range(n_blocks - 1):
            self.conv2.append(ConvBlockRes(out_channels, out_channels))

    def __call__(self, x, concat_tensor):
        for layer in self.conv1:
            x = layer(x)
        x = mx.concatenate([x, concat_tensor], axis=-1)
        for conv2 in self.conv2:
            x = conv2(x)
        return x


class Decoder(nn.Module):
    def __init__(self, in_channels: int, n_decoders: int, stride, n_blocks: int):
        super().__init__()
        self.layers = []
        for _ in range(n_decoders):
            out_channels = in_channels // 2
            self.layers.append(ResDecoderBlock(in_channels, out_channels, stride, n_blocks))
            in_channels = out_channels

    def __call__(self, x, concat_tensors):
        for i, layer in enumerate(self.layers):
            x = layer(x, concat_tensors[-1 - i])
        return x


class DeepUnet(nn.Module):
    def __init__(self, kernel_size, n_blocks, en_de_layers=5, inter_layers=4, in_channels=1, en_out_channels=16):
        super().__init__()
        self.encoder = Encoder(in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = Intermediate(
            self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks
        )
        self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def __call__(self, x):
        x, concat = self.encoder(x)
        x = self.intermediate(x)
        return self.decoder(x, concat)


class GRUWeights(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        h, i = hidden_size, input_size
        for suffix in ("", "_reverse"):
            setattr(self, f"weight_ih_l0{suffix}", mx.zeros((3 * h, i)))
            setattr(self, f"weight_hh_l0{suffix}", mx.zeros((3 * h, h)))
            setattr(self, f"bias_ih_l0{suffix}", mx.zeros((3 * h,)))
            setattr(self, f"bias_hh_l0{suffix}", mx.zeros((3 * h,)))


class BiGRU(nn.Module):
    """One-layer bidirectional GRU with PyTorch parameter names."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = GRUWeights(input_size, hidden_size)

    def _direction(self, x, suffix: str, reverse: bool):
        h_size = self.hidden_size
        w_ih = getattr(self.gru, f"weight_ih_l0{suffix}")
        w_hh = getattr(self.gru, f"weight_hh_l0{suffix}")
        b = getattr(self.gru, f"bias_ih_l0{suffix}") + getattr(self.gru, f"bias_hh_l0{suffix}")
        projected = x @ w_ih.T + b
        w_hh_t = w_hh.T
        batch = x.shape[0]
        h = mx.zeros((batch, h_size))
        outputs = []
        steps = range(x.shape[1] - 1, -1, -1) if reverse else range(x.shape[1])
        for t in steps:
            gi = projected[:, t, :]
            gh = h @ w_hh_t
            r = mx.sigmoid(gi[:, :h_size] + gh[:, :h_size])
            z = mx.sigmoid(gi[:, h_size : 2 * h_size] + gh[:, h_size : 2 * h_size])
            n = mx.tanh(gi[:, 2 * h_size :] + r * gh[:, 2 * h_size :])
            h = (1 - z) * n + z * h
            outputs.append(h)
        out = mx.stack(outputs, axis=1)
        return out[:, ::-1, :] if reverse else out

    def __call__(self, x):
        forward = self._direction(x, "", reverse=False)
        backward = self._direction(x, "_reverse", reverse=True)
        return mx.concatenate([forward, backward], axis=-1)


class E2E(nn.Module):
    def __init__(self, n_blocks, n_gru, kernel_size, en_de_layers=5, inter_layers=4, in_channels=1, en_out_channels=16):
        super().__init__()
        self.unet = DeepUnet(
            kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels
        )
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        self.fc = [BiGRU(3 * 128, 256), nn.Linear(512, 360)]

    def __call__(self, mel):
        x = self.unet(mel[..., None])
        x = self.cnn(x)
        # Match torch's (B, 3, T, 128) -> (B, T, 3, 128) -> flatten(-2) ordering.
        x = x.transpose(0, 1, 3, 2).reshape(x.shape[0], x.shape[1], -1)
        x = self.fc[0](x)
        x = self.fc[1](x)
        return mx.sigmoid(x)


class RMVPE:
    """RMVPE pitch tracker; ``infer_from_audio`` returns f0 in Hz per 10 ms."""

    def __init__(self, model_path, threshold: float = 0.03):
        self.model = E2E(4, 1, (2, 2))
        weights, _meta = mx.load(str(model_path), return_metadata=True)
        self.model.load_weights(list(weights.items()), strict=False)
        self.model.eval()
        self.mel = MelSpectrogram()
        self.threshold = threshold
        self.cents_mapping = np.pad(20 * np.arange(360) + 1997.3794084376191, (4, 4))

    def infer_from_audio(self, audio, thred: float | None = None) -> np.ndarray:
        thred = self.threshold if thred is None else thred
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        mel = self.mel(mx.array(audio))
        n_frames = mel.shape[0]
        n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
        if n_pad > 0:
            mel = mx.pad(mel, [(0, n_pad), (0, 0)])
        hidden = np.array(self.model(mel[None]))[0, :n_frames]
        cents = self.to_local_average_cents(hidden, thred=thred)
        f0 = 10 * (2 ** (cents / 1200))
        f0[f0 == 10] = 0
        return f0

    def to_local_average_cents(self, salience: np.ndarray, thred: float = 0.05) -> np.ndarray:
        center = np.argmax(salience, axis=1)
        salience = np.pad(salience, ((0, 0), (4, 4)))
        center += 4
        todo_salience = []
        todo_cents_mapping = []
        starts = center - 4
        ends = center + 5
        for idx in range(salience.shape[0]):
            todo_salience.append(salience[idx, starts[idx] : ends[idx]])
            todo_cents_mapping.append(self.cents_mapping[starts[idx] : ends[idx]])
        todo_salience = np.array(todo_salience)
        todo_cents_mapping = np.array(todo_cents_mapping)
        product_sum = np.sum(todo_salience * todo_cents_mapping, axis=1)
        weight_sum = np.sum(todo_salience, axis=1)
        devided = product_sum / weight_sum
        maxx = np.max(salience, axis=1)
        devided[maxx <= thred] = 0
        return devided
