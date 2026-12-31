"""FAISS feature retrieval for RVC (the ``.index`` file)."""

from __future__ import annotations

import numpy as np


class FeatureIndex:
    """Blends ContentVec features with their nearest neighbours in the index."""

    def __init__(self, path):
        import faiss

        self.path = str(path)
        self.index = faiss.read_index(self.path)
        self.big_npy = self.index.reconstruct_n(0, self.index.ntotal).astype(np.float32)

    @property
    def size(self) -> int:
        return int(self.index.ntotal)

    def blend(self, feats: np.ndarray, index_rate: float, k: int = 8) -> np.ndarray:
        """feats: (T, 768) float32 -> mixed features."""
        if index_rate <= 0.0:
            return feats
        score, ix = self.index.search(feats.astype(np.float32), k)
        if not (ix >= 0).all():
            return feats
        weight = np.square(1.0 / np.maximum(score, 1e-6))
        weight /= weight.sum(axis=1, keepdims=True)
        retrieved = np.sum(self.big_npy[ix] * weight[:, :, None], axis=1)
        return (index_rate * retrieved + (1.0 - index_rate) * feats).astype(np.float32)
