"""Read PyTorch checkpoint files without importing torch.

``torch.save`` writes a ZIP archive that holds a pickle (``data.pkl``) plus the
raw tensor storages. This module rebuilds the tensors with numpy only and uses a
restricted unpickler that never imports arbitrary classes, so opening a
checkpoint cannot execute code from it.
"""

from __future__ import annotations

import io
import pickle
import zipfile
from collections import OrderedDict

import numpy as np

_STORAGE_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
    "BFloat16Storage": np.uint16,
}


class _StorageType:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"StorageType({self.name})"


class _StorageRef:
    __slots__ = ("dtype", "key", "numel", "loader")

    def __init__(self, storage_type: _StorageType, key: str, numel: int, loader):
        if storage_type.name == "QuantizedStorage":
            raise pickle.UnpicklingError("quantized checkpoints are not supported")
        try:
            self.dtype = _STORAGE_DTYPES[storage_type.name]
        except KeyError as exc:
            raise pickle.UnpicklingError(
                f"unsupported storage type {storage_type.name}"
            ) from exc
        self.key = str(key)
        self.numel = int(numel)
        self.loader = loader

    def array(self) -> np.ndarray:
        return self.loader(self.key, self.dtype, self.numel)


class _TorchMarker:
    """Placeholder for torch classes/dtypes referenced by the pickle."""

    def __init__(self, module: str, name: str):
        self.module = module
        self.name = name

    def __repr__(self) -> str:
        return f"{self.module}.{self.name}"


class _CheckpointUnpickler(pickle.Unpickler):
    def __init__(self, fileobj: io.BytesIO, loader):
        super().__init__(fileobj)
        self._loader = loader

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or pid[0] != "storage":
            raise pickle.UnpicklingError(f"unsupported persistent id {pid!r}")
        _, storage_type, key, _location, numel = pid
        if not isinstance(storage_type, _StorageType):
            raise pickle.UnpicklingError(f"unsupported storage {storage_type!r}")
        return _StorageRef(storage_type, key, numel, self._loader)

    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch._utils":
            if name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return _rebuild_tensor
            if name == "_rebuild_parameter":
                return _rebuild_parameter
            if name == "_rebuild_parameter_with_state":
                return lambda data, *_: data
        if module in ("torch", "torch.storage") and name.endswith("Storage"):
            return _StorageType(name)
        if module == "torch":
            return _TorchMarker(module, name)
        raise pickle.UnpicklingError(
            f"refusing to load class {module}.{name} from checkpoint"
        )


def _storage_array(raw: bytes, dtype, numel: int) -> np.ndarray:
    if dtype == np.uint16:  # bfloat16 storage
        arr = np.frombuffer(raw, dtype="<u2", count=numel)
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return np.frombuffer(raw, dtype=np.dtype(dtype).newbyteorder("<"), count=numel)


def _rebuild_tensor(storage: _StorageRef, storage_offset, size, stride, *args):
    size = tuple(int(s) for s in size)
    stride = tuple(int(s) for s in stride)
    offset = int(storage_offset)
    if int(np.prod(size, dtype=np.int64)) == 0:
        return np.zeros(size, dtype=storage.dtype)
    base = storage.array()
    view = base[offset:]
    itemsize = base.dtype.itemsize
    out = np.lib.stride_tricks.as_strided(
        view, shape=size, strides=[s * itemsize for s in stride]
    )
    return out.copy() if out.ndim == 0 else np.ascontiguousarray(out)


def _rebuild_parameter(data, *args):
    return data


def read_checkpoint(path, zip_prefix: str | None = None):
    """Return the object stored in a torch checkpoint (tensors as numpy)."""
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        pkl_name = None
        if zip_prefix is not None:
            candidate = f"{zip_prefix.rstrip('/')}/data.pkl"
            if candidate in names:
                pkl_name = candidate
        if pkl_name is None:
            pkl_candidates = [n for n in names if n.endswith("data.pkl")]
            if not pkl_candidates:
                raise RuntimeError(
                    f"{path}: not a zip-format torch checkpoint "
                    "(legacy format is not supported)"
                )
            pkl_name = pkl_candidates[0]
        prefix = pkl_name[: -len("data.pkl")]
        raw_pkl = zf.read(pkl_name)

        def load_storage(key: str, dtype, numel: int) -> np.ndarray:
            name = f"{prefix}data/{key}"
            try:
                raw = zf.read(name)
            except KeyError as exc:
                raise RuntimeError(f"{path}: missing storage {name}") from exc
            return _storage_array(raw, dtype, numel)

        return _CheckpointUnpickler(io.BytesIO(raw_pkl), load_storage).load()
