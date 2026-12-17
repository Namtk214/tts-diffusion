"""Global normalization fixed from TRAIN / calibration data only.

* ``ScoreNormalizer``  : per-surrogate mean/std on the TRAIN unguided pool.
* ``OracleNormalizer`` : z(R*) mean/std on TRAIN ('fit') oracle labels.

Deliberately *global* (not per prompt pool as in the ImageNet MARTINI protocol)
so it is defined for unseen prompts, and never re-estimated from test labels or
guided samples.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .. import SCORE_COLUMNS
from ..utils import read_json, write_json


@dataclass
class ScoreNormalizer:
    columns: list[str] = field(default_factory=lambda: list(SCORE_COLUMNS))
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)
    fit_on: str = ""
    n: int = 0

    @classmethod
    def fit(cls, df: pd.DataFrame, columns=SCORE_COLUMNS, fit_on: str = "train_pool") -> "ScoreNormalizer":
        x = df[list(columns)].to_numpy(dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("non-finite surrogate scores in normalization data")
        std = x.std(axis=0, ddof=1)
        std = np.where(std < 1e-8, 1.0, std)
        return cls(list(columns), x.mean(axis=0).tolist(), std.tolist(), fit_on, len(x))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - np.asarray(self.mean)) / np.asarray(self.std)


@dataclass
class OracleNormalizer:
    mean: float = 0.0
    std: float = 1.0
    fit_on: str = ""
    n: int = 0
    oracle_hash: str = ""

    @classmethod
    def fit(cls, scores: np.ndarray, fit_on: str = "fit_labels", oracle_hash: str = "") -> "OracleNormalizer":
        s = np.asarray(scores, dtype=np.float64)
        sd = float(s.std(ddof=1)) if len(s) > 1 else 1.0
        return cls(float(s.mean()), sd if sd > 1e-8 else 1.0, fit_on, len(s), oracle_hash)

    def z(self, scores) -> np.ndarray:
        return (np.asarray(scores, dtype=np.float64) - self.mean) / self.std

    def inverse(self, z) -> np.ndarray:
        return np.asarray(z, dtype=np.float64) * self.std + self.mean


@dataclass
class Normalization:
    scores: ScoreNormalizer
    oracle: OracleNormalizer | None = None

    def save(self, path: str | Path) -> None:
        write_json(path, {"scores": asdict(self.scores),
                          "oracle": asdict(self.oracle) if self.oracle else None})

    @classmethod
    def load(cls, path: str | Path) -> "Normalization":
        d = read_json(path)
        return cls(ScoreNormalizer(**d["scores"]),
                   OracleNormalizer(**d["oracle"]) if d.get("oracle") else None)


def normalization_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "normalization.json"
