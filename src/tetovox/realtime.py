"""Streaming voice conversion for live (microphone) use.

Incoming 16 kHz audio is split into fixed hops. Each hop is converted together
with some trailing context, and the seam between consecutive conversions is
crossfaded by holding back a few milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pipeline import SAMPLE_RATE, VoiceConverter

FRAME = SAMPLE_RATE // 100


@dataclass
class StreamConfig:
    step_seconds: float = 0.2
    context_seconds: float = 0.5
    fade_seconds: float = 0.04


def _aligned(seconds: float, minimum: float = 0.01) -> int:
    """Seconds -> samples at 16 kHz, a multiple of the 10 ms model frame."""
    frames = max(1, int(round(seconds * 100)))
    return frames * FRAME


class StreamConverter:
    """Turns a continuous 16 kHz stream into converted audio blocks."""

    def __init__(
        self,
        vc: VoiceConverter,
        cfg: StreamConfig | None = None,
        pitch_shift: float | None = None,
        index_rate: float | None = None,
    ):
        self.vc = vc
        self.cfg = cfg or StreamConfig()
        self.step_in = _aligned(self.cfg.step_seconds)
        self.context_in = _aligned(self.cfg.context_seconds)
        self.fade_in = _aligned(self.cfg.fade_seconds)
        if self.fade_in >= self.step_in:
            raise ValueError("fade_seconds must be shorter than step_seconds")

        self.window_in = self.context_in + self.step_in + self.fade_in
        self.sr = int(vc.sr)
        self.hop_out = int(vc.hop_length)
        self.pitch_shift = pitch_shift
        self.index_rate = index_rate

        def out_samples(n_in: int) -> int:
            return (n_in // FRAME) * self.hop_out

        self.step_out = out_samples(self.step_in)
        self.fade_out = out_samples(self.fade_in)
        self._ramp = np.linspace(0.0, 1.0, self.fade_out, dtype=np.float32)
        self._window = np.zeros(self.window_in, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._carry: np.ndarray | None = None

    def warmup(self) -> None:
        """Run one throwaway conversion so the model is compiled before playback."""
        noise = np.random.default_rng(0).standard_normal(self.window_in)
        self.vc.convert_16k(
            (0.01 * noise).astype(np.float32),
            pitch_shift=self.pitch_shift,
            index_rate=self.index_rate,
        )

    def push(self, samples: np.ndarray) -> list[np.ndarray]:
        """Feed 16 kHz samples; return zero or more converted blocks (model rate)."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return []
        self._pending = (
            samples if self._pending.size == 0 else np.concatenate([self._pending, samples])
        )
        blocks: list[np.ndarray] = []
        while self._pending.size >= self.step_in:
            new = self._pending[: self.step_in]
            self._pending = self._pending[self.step_in :]
            self._window = np.concatenate([self._window[self.step_in :], new])
            y = self.vc.convert_16k(
                self._window,
                pitch_shift=self.pitch_shift,
                index_rate=self.index_rate,
            )
            y = np.asarray(y, dtype=np.float32).reshape(-1)
            need = self.step_out + self.fade_out
            if y.size < need:
                y = np.pad(y, (0, need - y.size))
            y = y[-need:]
            head = y[: self.fade_out]
            body = y[self.fade_out :]
            if self._carry is None:
                head = np.zeros(self.fade_out, dtype=np.float32)
            else:
                head = (1.0 - self._ramp) * self._carry + self._ramp * head
            self._carry = body[-self.fade_out :].copy()
            blocks.append(
                np.concatenate([head, body[: self.step_out - self.fade_out]]).astype(
                    np.float32
                )
            )
        return blocks

    def flush(self) -> list[np.ndarray]:
        """Return the audio held back for the last crossfade."""
        if self._carry is None:
            return []
        carry = self._carry
        self._carry = None
        return [carry]
