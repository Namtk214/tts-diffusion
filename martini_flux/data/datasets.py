"""Tensor datasets for mixer training / evaluation + prompt-embedding controls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import SCORE_COLUMNS


class PromptEmbeddings:
    """Frozen e(c) lookup with ablation modes.

    mode:
      normal   e(c)
      shuffle  e(pi(c)) for a fixed random permutation pi of the prompt set (prompt-level
               shuffle: all images of a prompt receive the same wrong embedding)
      drop     constant zero embedding for every prompt (removes prompt information; the
               same constant is used at train, val and test)
    """

    def __init__(self, ids: list[str], matrix: np.ndarray, kind: str = ""):
        self.ids = list(ids)
        self.matrix = np.asarray(matrix, dtype=np.float32)
        self.index = {pid: i for i, pid in enumerate(self.ids)}
        self.kind = kind

    @property
    def dim(self) -> int:
        return int(self.matrix.shape[1])

    @classmethod
    def load(cls, path: str | Path) -> "PromptEmbeddings":
        d = np.load(path, allow_pickle=False)
        return cls([str(x) for x in d["prompt_ids"]], d["embeddings"], str(d["kind"]) if "kind" in d else "")

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, prompt_ids=np.array(self.ids), embeddings=self.matrix, kind=np.array(self.kind))

    def get(self, prompt_ids: list[str], mode: str = "normal", seed: int = 0) -> np.ndarray:
        uniq = sorted(set(prompt_ids))
        if mode == "normal":
            mapping = {p: p for p in uniq}
        elif mode == "shuffle":
            perm = np.random.default_rng(seed).permutation(len(uniq))
            # derangement-ish: rotate if a prompt maps to itself
            mapping = {p: uniq[perm[i]] for i, p in enumerate(uniq)}
            fixed = [p for p in uniq if mapping[p] == p]
            if len(fixed) > 1:
                for a, b in zip(fixed, fixed[1:] + fixed[:1]):
                    mapping[a] = b
        elif mode == "drop":
            return np.zeros((len(prompt_ids), self.dim), dtype=np.float32)
        else:
            raise ValueError(mode)
        return self.matrix[[self.index[mapping[p]] for p in prompt_ids]]


@dataclass
class ValueData:
    R: torch.Tensor          # [N, 4] raw surrogate scores
    E: torch.Tensor          # [N, D] prompt embeddings (or [N, 0])
    y: torch.Tensor          # [N]   z(R*)
    prompt_ids: list[str]
    image_ids: list[str]

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class PrefData:
    R: torch.Tensor          # [M, K, 4]  ordered best -> worst
    E: torch.Tensor          # [M, D]
    prompt_ids: list[str]
    y: torch.Tensor | None = None   # [M, K] oracle z (evaluation only, never used in fitting)

    def __len__(self) -> int:
        return self.R.shape[0]


def _emb(emb: PromptEmbeddings | None, pids: list[str], mode: str, seed: int) -> torch.Tensor:
    if emb is None:
        return torch.zeros(len(pids), 0)
    return torch.from_numpy(emb.get(pids, mode, seed))


def make_value_data(cache: pd.DataFrame, image_ids: list[str], oracle_z: dict[str, float],
                    emb: PromptEmbeddings | None, emb_mode: str = "normal", emb_seed: int = 0
                    ) -> ValueData:
    df = cache.set_index("image_id").loc[list(image_ids)]
    pids = df["prompt_id"].tolist()
    R = torch.tensor(df[list(SCORE_COLUMNS)].to_numpy(np.float32))
    y = torch.tensor([oracle_z[i] for i in image_ids], dtype=torch.float32)
    return ValueData(R, _emb(emb, pids, emb_mode, emb_seed), y, pids, list(image_ids))


def make_pref_data(cache: pd.DataFrame, rankings: pd.DataFrame, emb: PromptEmbeddings | None,
                   emb_mode: str = "normal", emb_seed: int = 0,
                   oracle_z: dict[str, float] | None = None) -> PrefData:
    idx = cache.set_index("image_id")
    scores = idx[list(SCORE_COLUMNS)]
    R = np.stack([scores.loc[list(ids)].to_numpy(np.float32) for ids in rankings["ranked_image_ids"]])
    pids = rankings["prompt_id"].tolist()
    y = None
    if oracle_z is not None:
        y = torch.tensor([[oracle_z[i] for i in ids] for ids in rankings["ranked_image_ids"]],
                         dtype=torch.float32)
    return PrefData(torch.from_numpy(R), _emb(emb, pids, emb_mode, emb_seed), pids, y)


def rankings_from_scores(df: pd.DataFrame, oracle_z: dict[str, float], ranking_size: int,
                         sigma: float, seed: int, group_key: str = "prompt_id") -> pd.DataFrame:
    """Held-out PL rankings (e.g. on val / test prompts): one group of `ranking_size`
    images per prompt (first `ranking_size` labelled images in sorted order)."""
    from .feedback import gumbel_rankings
    groups = []
    for i, (pid, g) in enumerate(df.groupby(group_key)):
        ids = sorted(g["image_id"].tolist())[:ranking_size]
        if len(ids) == ranking_size:
            groups.append({"group_id": f"h{i:06d}", "group_order": i, "prompt_id": pid,
                           "image_ids": ids})
    return gumbel_rankings(pd.DataFrame(groups), oracle_z, sigma, 1, seed)
