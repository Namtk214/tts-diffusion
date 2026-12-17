"""Shared context for the pipeline scripts: splits, caches, normalization, datasets,
checkpoint naming.  CPU-only (GPU objects are built inside the scripts)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from . import SCORE_COLUMNS
from .config import Config, ckpt_path, data_path, results_path, samples_path
from .data import cache as C
from .data.datasets import PromptEmbeddings, make_pref_data, make_value_data, rankings_from_scores
from .data.normalization import Normalization, normalization_path
from .data.prompts import load_all_splits
from .utils import read_jsonl


@dataclass
class Ctx:
    cfg: Config
    verify_splits: bool = True
    _cache: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- paths
    @property
    def data_dir(self) -> Path:
        return data_path(self.cfg)

    def results(self, *p: str) -> Path:
        out = results_path(self.cfg, *p)
        out.parent.mkdir(parents=True, exist_ok=True)
        return out

    def samples(self, *p: str) -> Path:
        return samples_path(self.cfg, *p)

    # ---------------------------------------------------------------- prompts
    @cached_property
    def splits(self) -> dict[str, list[dict]]:
        return load_all_splits(self.data_dir, self.verify_splits)

    @cached_property
    def prompt_split(self) -> dict[str, str]:
        return {r["prompt_id"]: s for s, rs in self.splits.items() for r in rs}

    @cached_property
    def prompt_text(self) -> dict[str, str]:
        return {r["prompt_id"]: r["prompt"] for rs in self.splits.values() for r in rs}

    @cached_property
    def prompt_tags(self) -> dict[str, list[str]]:
        return {r["prompt_id"]: r["tags"] for rs in self.splits.values() for r in rs}

    def prompts(self, split: str) -> list[dict]:
        return self.splits[split]

    # ---------------------------------------------------------------- caches
    def score_cache(self, kinds=("pool",)) -> pd.DataFrame:
        key = ("cache", tuple(kinds))
        if key not in self._cache:
            self._cache[key] = C.load_score_cache(self.data_dir, kinds)
        return self._cache[key]

    @cached_property
    def norm(self) -> Normalization:
        return Normalization.load(normalization_path(self.data_dir))

    @cached_property
    def embeddings(self) -> PromptEmbeddings:
        kind = self.cfg["text_embedding"]["kind"]
        return PromptEmbeddings.load(self.data_dir / f"text_embeds_{kind}.npz")

    def training_labels(self) -> pd.DataFrame:
        return C.load_training_labels(self.data_dir, self.prompt_split)

    def eval_labels(self) -> pd.DataFrame:
        return C.load_eval_labels(self.data_dir, self.prompt_split)

    def oracle_z(self, labels: pd.DataFrame) -> dict[str, float]:
        if self.norm.oracle is None:
            raise RuntimeError("oracle normalizer not fitted yet (run 04_build_feedback.py)")
        z = self.norm.oracle.z(labels["oracle_score"].to_numpy())
        return dict(zip(labels["image_id"], z))

    # ---------------------------------------------------------------- feedback
    def feedback_value(self) -> pd.DataFrame:
        return pd.DataFrame(read_jsonl(self.data_dir / "feedback_value.jsonl"))

    def feedback_preference(self) -> pd.DataFrame:
        return pd.DataFrame(read_jsonl(self.data_dir / "feedback_preference.jsonl"))

    def feedback_val_value(self) -> pd.DataFrame:
        return pd.DataFrame(read_jsonl(self.data_dir / "feedback_val_value.jsonl"))

    def feedback_val_preference(self) -> pd.DataFrame:
        return pd.DataFrame(read_jsonl(self.data_dir / "feedback_val_preference.jsonl"))

    # ---------------------------------------------------------------- datasets
    def value_sets(self, budget: int, emb_mode: str = "normal", emb_seed: int = 0,
                   val_emb_mode: str = "normal"):
        from .data.feedback import value_subset
        labels = self.training_labels()
        oz = self.oracle_z(labels)
        cache = self.score_cache()
        sub, stats = value_subset(self.feedback_value(), budget)
        emb = self.embeddings
        train = make_value_data(cache, sub["image_id"].tolist(), oz, emb, emb_mode, emb_seed)
        val_ids = self.feedback_val_value()["image_id"].tolist()
        val = make_value_data(cache, val_ids, oz, emb, val_emb_mode)
        return train, val, stats

    def preference_sets(self, budget: int, emb_mode: str = "normal", emb_seed: int = 0,
                        val_emb_mode: str = "normal"):
        from .data.feedback import preference_subset
        cache = self.score_cache()
        rs = int(self.cfg["feedback"]["preference"]["ranking_size"])
        sub, stats = preference_subset(self.feedback_preference(), budget, rs)
        emb = self.embeddings
        train = make_pref_data(cache, sub, emb, emb_mode, emb_seed)
        val = make_pref_data(cache, self.feedback_val_preference(), emb, val_emb_mode)
        return train, val, stats

    def eval_value_set(self, emb_mode: str = "normal", emb_seed: int = 0):
        labels = self.eval_labels()
        oz = self.oracle_z(labels)
        return make_value_data(self.score_cache(), labels["image_id"].tolist(), oz, self.embeddings,
                               emb_mode, emb_seed), labels

    def eval_pref_set(self, emb_mode: str = "normal", emb_seed: int = 0):
        labels = self.eval_labels()
        oz = self.oracle_z(labels)
        pcfg = self.cfg["feedback"]["preference"]
        rk = rankings_from_scores(labels, oz, int(pcfg["ranking_size"]), float(pcfg["gumbel_sigma"]),
                                  seed=int(self.cfg["data"]["split_seed"]) + 7)
        return make_pref_data(self.score_cache(), rk, self.embeddings, emb_mode, emb_seed, oracle_z=oz)

    # ---------------------------------------------------------------- checkpoints
    def ckpt(self, regime: str, budget: int, method: str, seed: int, variant: str = "") -> Path:
        name = f"{method}{('_' + variant) if variant else ''}_s{seed}.pt"
        return ckpt_path(self.cfg, regime, f"b{budget}", name)

    def method_family(self, method: str) -> str:
        return self.cfg["methods"][method]["family"]

    def guidance_ckpt(self, method: str) -> Path | None:
        if self.method_family(method) == "none":
            return None
        g = self.cfg["guided"]
        return self.ckpt(g["regime"], int(g["budget"]), method, int(g["mixer_seed"]))

    def score_mean_std(self) -> tuple[list[float], list[float]]:
        s = self.norm.scores
        assert tuple(s.columns) == SCORE_COLUMNS
        return s.mean, s.std


def strengths_lock_path(ctx: Ctx) -> Path:
    return ctx.results("locked_strengths.json")


def pool_seeds(cfg: Config, split: str) -> list[int]:
    d = cfg["data"]
    n = d["pool_seeds_per_prompt"]
    n = int(n[split]) if isinstance(n, dict) else int(n)
    off = int(d.get("pool_seed_offset", 0))
    return list(range(off, off + n))


def eval_seeds(cfg: Config) -> list[int]:
    d = cfg["data"]
    return list(range(int(d["eval_seed_offset"]), int(d["eval_seed_offset"]) + int(d["eval_seeds_per_prompt"])))


def tilt_prompt_ids(ctx: Ctx, n: int | None = None) -> list[str]:
    """Fixed subset of TEST prompts for the E4 reference study (chosen by seed, not by results)."""
    n = n or int(ctx.cfg["evaluation"]["tilt"]["n_prompts"])
    ids = sorted(r["prompt_id"] for r in ctx.prompts("test"))
    rng = np.random.default_rng(int(ctx.cfg["data"]["split_seed"]) + 11)
    return sorted(rng.choice(ids, size=min(n, len(ids)), replace=False).tolist())


def strength_val_prompt_ids(ctx: Ctx, n: int | None = None) -> list[str]:
    """Fixed subset of VAL prompts for lambda selection (chosen by seed, not by results)."""
    n = n or int(ctx.cfg["guided"]["n_val_prompts_for_strength"])
    ids = sorted(r["prompt_id"] for r in ctx.prompts("val"))
    rng = np.random.default_rng(int(ctx.cfg["data"]["split_seed"]) + 13)
    return sorted(rng.choice(ids, size=min(n, len(ids)), replace=False).tolist())
