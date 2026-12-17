"""Step 00 - collect prompts, tag them, group into families and write LOCKED splits.

    python scripts/00_prepare_prompts.py --override configs/pilot.yaml \
        --sources third_party/fmrg/data/geneval_prompts/evaluation_metadata.jsonl data/raw/parti.jsonl \
        [--hf parti drawbench]

Splits are by prompt family (never by image).  Run once, BEFORE any scoring.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from martini_flux.config import add_config_args, config_from_args, data_path, run_dir
from martini_flux.data.prompts import build_prompt_table, load_raw_prompts, split_by_family, write_locked_splits
from martini_flux.utils import save_run_record, write_jsonl

HF_SOURCES = {
    # name: (dataset id, split, prompt column, category column)
    "parti": ("nateraw/parti-prompts", "train", "Prompt", "Category"),
    "drawbench": ("sayakpaul/drawbench", "train", "Prompts", "Category"),
}


def fetch_hf(name: str, out_dir: Path) -> Path:
    from datasets import load_dataset
    ds_id, split, pcol, ccol = HF_SOURCES[name]
    ds = load_dataset(ds_id, split=split)
    rows = [{"prompt": r[pcol], "tags": [], "category": r.get(ccol)} for r in ds if r.get(pcol)]
    path = out_dir / f"{name}.jsonl"
    write_jsonl(path, rows)
    return path


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--sources", nargs="*", default=[])
    ap.add_argument("--hf", nargs="*", default=[], choices=list(HF_SOURCES))
    ap.add_argument("--force", action="store_true", help="overwrite locked splits (only before scoring!)")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ddir = data_path(cfg)
    raw_dir = ddir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    sources = [Path(s) for s in args.sources]
    for name in args.hf:
        sources.append(fetch_hf(name, raw_dir))
    if not sources:
        raise SystemExit("no prompt sources given")
    raw = load_raw_prompts(sources)
    table = build_prompt_table(raw, float(cfg["data"]["family_jaccard_threshold"]))
    d = cfg["data"]
    n_need = int(d["n_train_prompts"]) + int(d["n_val_prompts"]) + int(d["n_test_prompts"])
    print(f"{len(table)} unique prompts, {len({r['family_id'] for r in table})} families; need {n_need}")
    if len(table) < n_need:
        raise SystemExit("not enough prompts for the requested split sizes")
    splits = split_by_family(table, int(d["n_train_prompts"]), int(d["n_val_prompts"]),
                             int(d["n_test_prompts"]), int(d["split_seed"]))
    for s, rs in splits.items():
        print(f"  {s}: {len(rs)} prompts / {len({r['family_id'] for r in rs})} families")
    manifest = write_locked_splits(splits, ddir, force=args.force,
                                   extra={"sources": [str(s) for s in sources], "seed": int(d["split_seed"])})
    save_run_record(run_dir(cfg, "00_prompts"), cfg, {"splits": manifest})


if __name__ == "__main__":
    main()
