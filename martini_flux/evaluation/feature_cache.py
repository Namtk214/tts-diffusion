"""On-disk cache of DINOv2 features keyed by image id (npz)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


class FeatureCache:
    def __init__(self, path: str | Path, extractor=None):
        self.path = Path(path)
        self.extractor = extractor
        self.feats: dict[str, np.ndarray] = {}
        if self.path.exists():
            d = np.load(self.path, allow_pickle=False)
            self.feats = dict(zip([str(x) for x in d["ids"]], d["feats"]))

    def get(self, ids: list[str], paths: list[str | Path], batch_size: int = 32) -> np.ndarray:
        missing = [(i, p) for i, p in zip(ids, paths) if i not in self.feats]
        if missing:
            if self.extractor is None:
                raise RuntimeError(f"{len(missing)} features missing and no extractor given")
            for s in range(0, len(missing), 256):
                chunk = missing[s:s + 256]
                F = self.extractor([Image.open(p) for _, p in chunk], batch_size=batch_size)
                for (i, _), f in zip(chunk, F):
                    self.feats[i] = f
            self.save()
        return np.stack([self.feats[i] for i in ids]) if ids else np.zeros((0, 1))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ids = list(self.feats)
        np.savez(self.path, ids=np.array(ids), feats=np.stack([self.feats[i] for i in ids]))
