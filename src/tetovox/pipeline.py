"""Voice conversion pipeline: ContentVec -> index -> pitch -> NSF HiFi-GAN."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

import mlx.core as mx

from .convert import RVC_CONFIG_KEYS
from .logs import get_logger
from .rvc.hubert import HuBERT
from .rvc.index import FeatureIndex
from .rvc.models import SynthesizerTrnMs768NSFsid
from .rvc.rmvpe import RMVPE
from .rvc.weights import load_safetensors

SAMPLE_RATE = 16000
F0_MIN = 50
F0_MAX = 1100
F0_MEL_MIN = 1127 * np.log(1 + F0_MIN / 700)
F0_MEL_MAX = 1127 * np.log(1 + F0_MAX / 700)


@dataclass
class PipelineConfig:
    model: str
    index: str | None = None
    embedder: str | None = None
    rmvpe: str = "models/rmvpe/rmvpe.safetensors"
    pitch_shift: float = 12.0
    index_rate: float = 0.5
    dtype: str = "float32"


def f0_to_coarse(f0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate unvoiced gaps, pitch-shift and return (coarse, continuous)."""
    f0 = np.asarray(f0, dtype=np.float32).copy()
    uv = f0 == 0
    if np.any(~uv):
        f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
    f0_mel = 1127 * np.log(1 + f0 / 700)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - F0_MEL_MIN) * 254 / (F0_MEL_MAX - F0_MEL_MIN) + 1
    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > 255] = 255
    coarse = np.rint(f0_mel).astype(np.int64)
    return coarse, f0


class VoiceConverter:
    """Loads a converted RVC v2 model and converts 16 kHz mono audio."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.log = get_logger("pipeline")
        self.dtype = mx.float16 if cfg.dtype == "float16" else mx.float32

        weights, meta = load_safetensors(cfg.model)
        model_cfg = json.loads(meta["config"])
        if not model_cfg.get("f0", True):
            raise NotImplementedError("only pitch (f0/NSF) RVC models are supported")
        self.sr = int(model_cfg["sr"])
        self.hop_length = int(np.prod(model_cfg["upsample_rates"]))
        self.net_g = SynthesizerTrnMs768NSFsid(
            *[model_cfg[k] for k in RVC_CONFIG_KEYS]
        )
        weights = {k: v.astype(self.dtype) for k, v in weights.items()}
        self.net_g.load_weights(list(weights.items()), strict=False)
        self.net_g.eval()

        embedder = cfg.embedder
        if embedder is None:
            from pathlib import Path

            for candidate in (
                Path(cfg.model).parent.parent / "contentvec" / "contentvec.safetensors",
                Path(cfg.model).parent.parent / "hubert_base" / "hubert.safetensors",
            ):
                if candidate.exists():
                    embedder = str(candidate)
                    break
        if embedder is None:
            raise FileNotFoundError(
                "no HuBERT/ContentVec safetensors found; pass --embedder or run setup.sh"
            )
        self.hubert = HuBERT.from_safetensors(embedder)
        if self.dtype != mx.float32:
            self.hubert.set_dtype(self.dtype)
        self.hubert.eval()

        self.rmvpe = RMVPE(cfg.rmvpe)
        self.index = FeatureIndex(cfg.index) if cfg.index else None
        if self.index is not None:
            self.log.info("loaded index %s (%d vectors)", cfg.index, self.index.size)
        self.log.info("loaded voice model %s (%d Hz)", cfg.model, self.sr)

    def convert_16k(
        self,
        audio: np.ndarray,
        pitch_shift: float | None = None,
        index_rate: float | None = None,
        noise: np.ndarray | None = None,
    ) -> np.ndarray:
        """Convert a 16 kHz mono context buffer; returns audio at the model rate."""
        pitch_shift = self.cfg.pitch_shift if pitch_shift is None else pitch_shift
        index_rate = self.cfg.index_rate if index_rate is None else index_rate
        audio = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        if audio.size < 160:
            return np.zeros(int(audio.size * self.sr / SAMPLE_RATE), dtype=np.float32)
        p_len = audio.size // 160

        feats = self.hubert(mx.array(audio, dtype=self.dtype)[None])
        feats = mx.concatenate([feats, feats[:, -1:, :]], axis=1)
        feats = mx.repeat(feats, 2, axis=1)
        if feats.shape[1] < p_len:
            feats = mx.concatenate(
                [feats, mx.repeat(feats[:, -1:, :], p_len - feats.shape[1], axis=1)], axis=1
            )
        feats = feats[:, :p_len, :]
        feats_np = np.array(feats.astype(mx.float32))[0]
        if self.index is not None and index_rate > 0:
            feats_np = self.index.blend(feats_np, index_rate)
        feats = mx.array(feats_np, dtype=self.dtype)[None]

        f0 = self.rmvpe.infer_from_audio(audio)
        if f0.shape[0] < p_len:
            f0 = np.pad(f0, (0, p_len - f0.shape[0]))
        f0 = f0[:p_len] * (2 ** (pitch_shift / 12))
        coarse, nsff0 = f0_to_coarse(f0)

        lengths = mx.array([p_len], dtype=mx.int32)
        sid = mx.array([0], dtype=mx.int32)
        noise_arr = None if noise is None else mx.array(noise, dtype=feats.dtype)
        out, _, _ = self.net_g.infer(
            feats, lengths, mx.array(coarse)[None], mx.array(nsff0)[None], sid, noise=noise_arr
        )
        out = np.array(out.astype(mx.float32))[0, :, 0]
        return out
