"""MLX mel spectrogram matching the RMVPE front-end (librosa-compatible)."""

from __future__ import annotations

import numpy as np

import mlx.core as mx


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float | None = None,
    htk: bool = False,
    norm: str | None = "slaney",
) -> np.ndarray:
    """(n_mels, n_fft // 2 + 1) triangular filterbank, as librosa builds it."""
    if fmax is None:
        fmax = sr / 2
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0, sr / 2, n_freqs)
    if htk:
        min_mel, max_mel = hz_to_mel(fmin), hz_to_mel(fmax)
    else:
        min_mel, max_mel = hz_to_mel(fmin), hz_to_mel(fmax)
    mels = np.linspace(min_mel, max_mel, n_mels + 2)
    mel_f = mel_to_hz(mels)
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))
    if norm == "slaney":
        enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
        weights *= enorm[:, None]
    return weights


def hann_window(n_fft: int) -> np.ndarray:
    n = np.arange(n_fft)
    return (0.5 - 0.5 * np.cos(2 * np.pi * n / n_fft)).astype(np.float32)


def _reflect_pad_indices(length: int, pad: int) -> np.ndarray:
    idx = np.arange(-pad, length + pad)
    idx = np.abs(idx)
    idx = np.where(idx >= length, 2 * (length - 1) - idx, idx)
    return idx.astype(np.int64)


def stft_magnitude(x: mx.array, n_fft: int, hop_length: int, window: mx.array, center: bool = True) -> mx.array:
    """(T,) waveform -> (frames, n_fft // 2 + 1) magnitude, like torch.stft."""
    if center:
        pad = n_fft // 2
        idx = mx.array(_reflect_pad_indices(x.shape[0], pad))
        x = x[idx]
    n_frames = 1 + (x.shape[0] - n_fft) // hop_length
    frame_idx = mx.arange(n_frames)[:, None] * hop_length + mx.arange(n_fft)[None, :]
    frames = x[frame_idx] * window[None, :]
    spec = mx.fft.rfft(frames, axis=-1)
    return mx.abs(spec)


class MelSpectrogram:
    """Log-mel front-end used by RMVPE (16 kHz, 128 mels, HTK mel scale)."""

    def __init__(self, sr=16000, n_mels=128, n_fft=1024, win_length=1024, hop_length=160, fmin=30, fmax=8000, clamp=1e-5):
        self.sr = sr
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.clamp = clamp
        self.mel_basis = mx.array(mel_filterbank(sr, n_fft, n_mels, fmin, fmax, htk=True))
        self.window = mx.array(hann_window(win_length))

    def __call__(self, audio: mx.array, center: bool = True) -> mx.array:
        """(T,) or (1, T) waveform -> (T_mel, n_mels) log mel."""
        audio = audio.reshape(-1).astype(mx.float32)
        magnitude = stft_magnitude(audio, self.n_fft, self.hop_length, self.window, center=center)
        mel = magnitude @ self.mel_basis.T
        return mx.log(mx.maximum(mel, self.clamp))
