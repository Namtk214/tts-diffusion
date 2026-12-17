"""Step 02 - merge score-cache shards, compute frozen prompt embeddings, fit the
TRAIN-pool surrogate normalization.

    python scripts/02_cache_and_embed.py --override configs/pilot.yaml [--embed_kinds clip_pooled t5_masked_mean]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from martini_flux import SCORE_COLUMNS
from martini_flux.config import add_config_args, config_from_args, run_dir
from martini_flux.data.cache import score_cache_path
from martini_flux.data.normalization import Normalization, ScoreNormalizer, normalization_path
from martini_flux.pipeline import Ctx
from martini_flux.utils import save_run_record, write_table


def merge_parts(ctx: Ctx) -> pd.DataFrame:
    parts = sorted((ctx.data_dir / "cache_parts").glob("*.parquet"))
    if not parts:
        raise SystemExit("no cache parts found; run 01_generate_pool.py first")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = df.drop_duplicates("image_id", keep="last").sort_values("image_id").reset_index(drop=True)
    for col in ("sampler_hash", "surrogate_hash", "flowmap_id"):
        vals = df[col].dropna().unique()
        if len(vals) > 1:
            raise SystemExit(f"cache mixes several {col} values {vals}: sampler / surrogates changed "
                             f"mid-collection. Regenerate instead of mixing.")
    missing = df[list(SCORE_COLUMNS)].isna().any(axis=1)
    if missing.any():
        raise SystemExit(f"{int(missing.sum())} rows lack surrogate scores (generated with --no_score?)")
    if not np.isfinite(df[list(SCORE_COLUMNS)].to_numpy()).all():
        raise SystemExit("non-finite surrogate scores in cache")
    split_of = ctx.prompt_split
    bad = df[df["prompt_id"].map(split_of) != df["split"]]
    if len(bad):
        raise SystemExit(f"{len(bad)} cache rows have a split inconsistent with the locked prompt splits")
    return df


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--embed_kinds", nargs="*", default=None)
    ap.add_argument("--skip_embed", action="store_true")
    ap.add_argument("--force_renorm", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)

    df = merge_parts(ctx)
    write_table(df, score_cache_path(ctx.data_dir))
    print(f"score cache: {len(df)} rows -> {score_cache_path(ctx.data_dir)}")
    print(df.groupby(["kind", "split"]).size())

    # --- normalization (train pool only) ---
    npath = normalization_path(ctx.data_dir)
    train_pool = df[(df["kind"] == "pool") & (df["split"] == "train")]
    sn = ScoreNormalizer.fit(train_pool, fit_on=f"train_pool(n={len(train_pool)})")
    if npath.exists() and not args.force_renorm:
        old = Normalization.load(npath)
        if not np.allclose(old.scores.mean, sn.mean) or not np.allclose(old.scores.std, sn.std):
            raise SystemExit("normalization.json exists and differs from the current train pool; "
                             "use --force_renorm (then retrain every mixer).")
        print("normalization unchanged")
    else:
        old = Normalization.load(npath) if npath.exists() else None
        Normalization(sn, old.oracle if old else None).save(npath)
        print(f"surrogate normalization: mean={np.round(sn.mean, 4)} std={np.round(sn.std, 4)}")

    # --- prompt embeddings ---
    if not args.skip_embed:
        from martini_flux.models.text_embed import compute_prompt_embeddings
        te = cfg["text_embedding"]
        kinds = args.embed_kinds or [te["kind"]]
        allp = [r for s in ("train", "val", "test") for r in ctx.prompts(s)]
        for kind in kinds:
            emb = compute_prompt_embeddings(allp, kind, cfg["generator"]["base_model_id"],
                                            cfg["generator"].get("base_model_revision"),
                                            l2_normalize=bool(te.get("l2_normalize", True)),
                                            t5_max_length=int(te.get("t5_max_length", 512)))
            out = ctx.data_dir / f"text_embeds_{kind}.npz"
            emb.save(out)
            print(f"prompt embeddings {kind}: {emb.matrix.shape} -> {out}")
    save_run_record(run_dir(cfg, "02_cache"), cfg, {"n_rows": len(df)})


if __name__ == "__main__":
    main()
