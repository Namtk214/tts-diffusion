"""CPU-only end-to-end dry run of the mixer half of the pipeline on SYNTHETIC data.

Fakes steps 00-03 (prompts, unguided cache, prompt embeddings, oracle labels) with a known
prompt-dependent oracle, then runs the REAL scripts 04 -> 05 -> 06 -> 12.  Useful to check the
plumbing locally before a GPU server is available.  The synthetic oracle is

    R*(x,c) = 2 + 1.5 * w(c)^T z(R(x,c)) + 0.3 * eps,   w(c) = w0 + A tanh(B e(c))

so the prompt-conditioned mixers (O1/O2) SHOULD beat the global linear B4 here, and the
prompt-shuffle controls SHOULD hurt them.  Nothing here says anything about FLUX.

    python scripts/synthetic_dry_run.py [--out runs/synthetic_dryrun] [--fast]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from martini_flux import SCORE_COLUMNS
from martini_flux.config import load_config
from martini_flux.data import cache as C
from martini_flux.data.datasets import PromptEmbeddings
from martini_flux.data.feedback import plan_fit_labels, plan_per_prompt_labels
from martini_flux.data.normalization import Normalization, ScoreNormalizer
from martini_flux.data.prompts import build_prompt_table, split_by_family, write_locked_splits
from martini_flux.pipeline import pool_seeds

MEAN = np.array([0.27, 0.3, 32.0, 21.5])
STD = np.array([0.02, 0.9, 3.0, 0.8])


def synth_prompt_rows(n: int) -> list[dict]:
    objs = ["dog", "cat", "car", "tree", "house", "boat", "bird", "chair", "lamp", "clock", "horse",
            "robot", "castle", "guitar", "cake"]
    styles = ["an oil painting of", "a photo of", "a watercolor sketch of", "a 3d render of"]
    rows = []
    for i in range(n):
        o, o2 = objs[i % len(objs)], objs[(i * 7 + 3) % len(objs)]
        kind = i % 4
        if kind == 0:
            t = f"{styles[i % 4]} a {o} in scene {i}"
        elif kind == 1:
            t = f"a {o} to the left of a {o2}, view {i}"
        elif kind == 2:
            t = f"a photo of {['two', 'three', 'four'][i % 3]} {o}s, shot {i}"
        else:
            t = f'a shop sign that says "{o} {i}" above a {o2}'
        rows.append({"prompt": t, "source": "synthetic", "given_tags": []})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "synthetic_dryrun"))
    ap.add_argument("--fast", action="store_true", help="fewer epochs / bootstrap reps")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    sets = [f"project.root={out.as_posix()}", "text_embedding.kind=clip_pooled"]
    if args.fast:
        sets += ["mixers.max_epochs=600", "mixers.patience=100", "evaluation.bootstrap_reps=100"]
    cli = ["--config", str(ROOT / "configs" / "default.yaml"), "--override", str(ROOT / "configs" / "pilot.yaml")]
    for s in sets:
        cli += ["--set", s]
    cfg = load_config(ROOT / "configs" / "default.yaml", [ROOT / "configs" / "pilot.yaml"], sets)
    ddir = out / "data"
    rng = np.random.default_rng(0)

    # ---- 00: prompts ----
    table = build_prompt_table(synth_prompt_rows(260), 0.8)
    d = cfg["data"]
    splits = split_by_family(table, int(d["n_train_prompts"]), int(d["n_val_prompts"]), int(d["n_test_prompts"]),
                             int(d["split_seed"]))
    write_locked_splits(splits, ddir)

    # ---- prompt embeddings + latent prompt-dependent oracle weights ----
    allp = [r for s in ("train", "val", "test") for r in splits[s]]
    D = 32
    E = rng.normal(size=(len(allp), D)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    PromptEmbeddings([r["prompt_id"] for r in allp], E, kind="clip_pooled").save(ddir / "text_embeds_clip_pooled.npz")
    w0 = np.array([0.6, 0.4, 0.15, 0.3])
    A = rng.normal(scale=0.5, size=(4, 3))
    B = rng.normal(scale=3.0, size=(3, D))
    W = {r["prompt_id"]: w0 + A @ np.tanh(B @ E[i]) for i, r in enumerate(allp)}
    offset = {r["prompt_id"]: 0.5 * rng.normal() for r in allp}

    # ---- 01/02: unguided score cache ----
    L = np.linalg.cholesky(np.array([[1, .5, .3, .5], [.5, 1, .3, .5], [.3, .3, 1, .4], [.5, .5, .4, 1]]))
    rows, oracle = [], {}
    for s in ("train", "val", "test"):
        for r in splits[s]:
            pid = r["prompt_id"]
            for seed in pool_seeds(cfg, s):
                z = L @ rng.normal(size=4)
                iid = C.image_id_for(pid, seed)
                rows.append({"image_id": iid, "prompt_id": pid, "split": s, "kind": "pool", "seed": seed,
                             "image_path": f"pool/{pid}/{seed:06d}.png", "latent_path": None,
                             "score_source": "synthetic", "generator_id": "synthetic", "flowmap_id": "synthetic",
                             "fmrg_commit": None, "sampler_hash": "synthetic", "surrogate_hash": "synthetic",
                             **dict(zip(SCORE_COLUMNS, MEAN + STD * z))})
                oracle[iid] = 2.0 + 1.5 * float(W[pid] @ z) + offset[pid] + 0.3 * rng.normal()
    cache = pd.DataFrame(rows)
    C.upsert_score_cache(ddir, cache)
    Normalization(ScoreNormalizer.fit(cache[cache["split"] == "train"], fit_on="synthetic_train_pool")).save(
        ddir / "normalization.json")

    # ---- 03: oracle labels, by role, via the real labeling plans ----
    fb, seed = cfg["feedback"], int(d["split_seed"])
    plans = {
        "fit": plan_fit_labels(cache[cache["split"] == "train"], [int(b) for b in fb["budgets"]],
                               int(fb["value"]["images_per_prompt"]), int(fb["preference"]["ranking_size"]), seed),
        "val": plan_per_prompt_labels(cache[cache["split"] == "val"], int(fb["val"]["images_per_prompt"]), seed),
        "eval": plan_per_prompt_labels(cache[cache["split"] == "test"], int(fb["eval"]["images_per_prompt"]), seed + 1),
    }
    for role, plan in plans.items():
        C.write_oracle_labels(ddir, role, plan.assign(oracle_score=plan["image_id"].map(oracle),
                                                      oracle_hash="synthetic", oracle_model="synthetic"))
        print(f"synthetic oracle labels {role}: {len(plan)}")

    # ---- real scripts ----
    for script, extra in (("04_build_feedback.py", []), ("05_train_mixers.py", ["--regime", "both"]),
                          ("06_eval_recovery.py", []), ("12_report.py", ["--out", str(out / "report.md")])):
        cmd = [sys.executable, str(ROOT / "scripts" / script)] + cli + extra
        print(f"\n=== {script} ===", flush=True)
        subprocess.run(cmd, check=True)
    print(f"\nsynthetic dry run OK -> {out / 'report.md'}")


if __name__ == "__main__":
    main()
