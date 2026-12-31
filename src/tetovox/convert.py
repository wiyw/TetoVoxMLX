"""Convert PyTorch checkpoints (RVC v2, HuBERT/ContentVec, RMVPE) to MLX-ready
safetensors.

Weights are folded (``weight_norm``), re-laid out for MLX convolutions and
written with metadata describing the model. The checkpoint reader is pure
numpy (see :mod:`tetovox.torch_zip`), so conversion does not need torch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from .torch_zip import read_checkpoint

RVC_CONFIG_KEYS = [
    "spec_channels",
    "segment_size",
    "inter_channels",
    "hidden_channels",
    "filter_channels",
    "n_heads",
    "n_layers",
    "kernel_size",
    "p_dropout",
    "resblock",
    "resblock_kernel_sizes",
    "resblock_dilation_sizes",
    "upsample_rates",
    "upsample_initial_channel",
    "upsample_kernel_sizes",
    "spk_embed_dim",
    "gin_channels",
    "sr",
]


def _norm_dim(g: np.ndarray, v: np.ndarray) -> int:
    for i in range(v.ndim):
        if g.shape[i] == v.shape[i] and g.shape[i] != 1:
            return i
    return 0


def _fold(g: np.ndarray, v: np.ndarray) -> np.ndarray:
    dim = _norm_dim(g, v)
    axes = tuple(i for i in range(v.ndim) if i != dim)
    norm = np.sqrt(np.sum(v.astype(np.float32) ** 2, axis=axes, keepdims=True))
    return (g.astype(np.float32) * v.astype(np.float32) / norm).astype(v.dtype)


def fold_weight_norm(sd: dict) -> dict:
    """Replace weight_g/weight_v (or parametrizations) with plain weights."""
    out = {}
    pairs = {}
    for k, v in sd.items():
        if k.endswith(".weight_g"):
            pairs.setdefault(k[: -len(".weight_g")], {})["g"] = v
        elif k.endswith(".weight_v"):
            pairs.setdefault(k[: -len(".weight_v")], {})["v"] = v
        elif k.endswith(".parametrizations.weight.original0"):
            base = k[: -len(".parametrizations.weight.original0")]
            pairs.setdefault(base, {})["g"] = v
        elif k.endswith(".parametrizations.weight.original1"):
            base = k[: -len(".parametrizations.weight.original1")]
            pairs.setdefault(base, {})["v"] = v
        elif k.endswith("num_batches_tracked"):
            continue
        else:
            out[k] = v
    for base, pair in pairs.items():
        if "g" not in pair or "v" not in pair:
            raise ValueError(f"incomplete weight_norm pair for {base}")
        out[base + ".weight"] = _fold(pair["g"], pair["v"])
    return out


def conv1d_layout(w: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.transpose(w, (0, 2, 1)))


def convt1d_layout(w: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.transpose(w, (1, 2, 0)))


def conv2d_layout(w: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.transpose(w, (0, 2, 3, 1)))


def convt2d_layout(w: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.transpose(w, (1, 2, 3, 0)))


def _as_tensors(sd: dict) -> dict:
    return {
        k: np.ascontiguousarray(v)
        for k, v in sd.items()
        if isinstance(v, np.ndarray)
    }


def _rvc_config(ck: dict) -> dict:
    config = ck.get("config")
    sr = ck.get("sr")
    if isinstance(config, list):
        names = RVC_CONFIG_KEYS[: len(config)]
        cfg = dict(zip(names, config))
        if "sr" in cfg:
            sr = cfg["sr"]
    elif isinstance(config, dict):
        cfg = dict(config)
    else:
        raise ValueError("RVC checkpoint has no usable 'config' entry")
    if sr is None:
        raise ValueError("RVC checkpoint has no sampling rate")
    cfg["sr"] = int(sr)
    cfg["version"] = str(ck.get("version", "v2"))
    cfg["f0"] = bool(ck.get("f0", True))
    cfg["spk_embed_dim"] = int(cfg.get("spk_embed_dim", 1))
    return cfg


def convert_rvc(src: str | Path, dst: str | Path, keep_posterior: bool = False) -> dict:
    """Convert an RVC v2 ``.pth`` checkpoint to safetensors for the MLX engine."""
    ck = read_checkpoint(src)
    if isinstance(ck, dict) and "weight" in ck:
        sd = ck["weight"]
        cfg = _rvc_config(ck)
    else:
        sd = ck
        cfg = {"sr": 40000, "version": "v2", "f0": True, "spk_embed_dim": 1}
    sd = fold_weight_norm(dict(sd))
    converted = {}
    for k, v in sd.items():
        if k.startswith("enc_q.") and not keep_posterior:
            continue
        if not isinstance(v, np.ndarray):
            continue
        if v.ndim == 3 and not k.endswith(("emb_rel_k", "emb_rel_v")):
            v = convt1d_layout(v) if ".ups." in k else conv1d_layout(v)
        converted[k] = v
    meta = {
        "format": "rvc-mlx",
        "sr": str(cfg["sr"]),
        "version": str(cfg["version"]),
        "f0": "1" if cfg["f0"] else "0",
        "config": json.dumps(cfg),
    }
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    save_file(_as_tensors(converted), str(dst), metadata=meta)
    return {"tensors": len(converted), "sr": cfg["sr"], "config": cfg}


def convert_hubert(src: str | Path, dst: str | Path, drop_final_proj: bool = False) -> dict:
    """Convert a HuggingFace-format HuBERT/ContentVec checkpoint."""
    src = Path(src)
    if src.is_dir():
        bin_path = src / "pytorch_model.bin"
        cfg_path = src / "config.json"
    else:
        bin_path = src
        cfg_path = src.parent / "config.json"
    cfg = json.loads(Path(cfg_path).read_text()) if Path(cfg_path).exists() else {}
    sd = fold_weight_norm(dict(read_checkpoint(bin_path)))
    converted = {}
    for k, v in sd.items():
        if not isinstance(v, np.ndarray):
            continue
        if k in ("masked_spec_embed", "quantizer.weight_proj.weight", "quantizer.weight_proj.bias"):
            continue
        if k in ("quantizer.codevectors",) or k.startswith("quantizer."):
            continue
        if drop_final_proj and k.startswith("final_proj."):
            continue
        if v.ndim == 3:
            v = conv1d_layout(v)
        converted[k] = v
    meta = {"format": "hubert-mlx", "config": json.dumps(cfg)}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    save_file(_as_tensors(converted), str(dst), metadata=meta)
    return {"tensors": len(converted), "config": cfg}


def convert_rmvpe(src: str | Path, dst: str | Path) -> dict:
    """Convert the RMVPE pitch model (``rmvpe.pt``) to safetensors."""
    sd = fold_weight_norm(dict(read_checkpoint(src)))
    converted = {}
    for k, v in sd.items():
        if not isinstance(v, np.ndarray):
            continue
        if v.ndim == 4:
            if k.startswith("unet.decoder.layers.") and ".conv1.0." in k:
                v = convt2d_layout(v)
            else:
                v = conv2d_layout(v)
        converted[k] = v
    meta = {"format": "rmvpe-mlx"}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    save_file(_as_tensors(converted), str(dst), metadata=meta)
    return {"tensors": len(converted)}


def convert_all(models_dir: str | Path = "models") -> dict:
    """Convert the standard model layout used by download_models.py."""
    models = Path(models_dir)
    results = {}
    rvc_src = sorted((models / "teto").glob("*.pth"))
    if rvc_src:
        results["rvc"] = convert_rvc(rvc_src[0], models / "teto" / "teto.safetensors")
    contentvec = models / "contentvec"
    if (contentvec / "pytorch_model.bin").exists():
        results["hubert"] = convert_hubert(
            contentvec, models / "contentvec" / "contentvec.safetensors"
        )
    elif (models / "hubert_base" / "pytorch_model.bin").exists():
        results["hubert"] = convert_hubert(
            models / "hubert_base", models / "hubert_base" / "hubert.safetensors"
        )
    rmvpe = models / "rmvpe" / "rmvpe.pt"
    if rmvpe.exists():
        results["rmvpe"] = convert_rmvpe(rmvpe, models / "rmvpe" / "rmvpe.safetensors")
    return results
