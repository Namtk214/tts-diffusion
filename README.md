# MARTINI → FLUX Text-to-Image: reproduction + prompt-conditioned mixer

Implementation of [MARTINI_FLUX_T2I_Reproduction_and_Extension_Plan.md](MARTINI_FLUX_T2I_Reproduction_and_Extension_Plan.md).
Learn a reward `g(R, e(c))` that mixes 4 surrogate rewards `R = [HPS, ImageReward, CLIP, PickScore]` to
approximate one fixed VLM oracle `R*` (Skywork-VL-Reward-7B), then use `g` inside **FMRG** on a
**FLUX.1-dev Flow Map** (frozen) and test whether a *shared, prompt-conditioned* mixer generalizes to unseen prompts.

> Status: code complete, **not yet run on GPU**. The CPU parts (data protocol, mixers, losses, training,
> metrics, scripts 04→05→06→12) are covered by `pytest` and by a synthetic end-to-end dry run.
> The GPU parts (FLUX/FMRG, surrogates, oracle, DINOv2) are written against the official FMRG code
> (commit `be485ba`) and must be validated by **P0** (`07_sanity.py`) before any oracle spending.

## Layout

```text
configs/default.yaml        every fixed knob (models, commits, sampler, FMRG mode, β, budgets, mixers)
configs/pilot.yaml          pilot override: 100/20/20 prompts, budgets 128/256/512
martini_flux/
  data/prompts.py           tagging, prompt families, family-level split, hash-locked split files
  data/cache.py             score cache + oracle labels separated by role (fit/val/eval/reference/guided), leakage guard
  data/normalization.py     global z: surrogates from TRAIN pool, oracle from TRAIN labels
  data/feedback.py          nested oracle budgets (unique images), value sets, Gumbel-PL rankings
  data/datasets.py          tensors + prompt-embedding controls (shuffle / drop)
  mixers/base.py            B1 single, B2 calibrated single, B3 uniform, B4 linear, B5 MLP, O1 gate, O2 gate+residual
  training/                 MSE / Plackett–Luce (separate regimes), ridge, full-batch Adam + early stop, calibration
  guidance/fmrg_bridge.py   FMRG import, FLUX sampler, MixerRewardModel (drop-in for FMRG RewardEnsemble), matched noise
  guidance/surrogates.py    batched differentiable HPS/IR/CLIP/Pick (FMRG loaders + preprocessing)
  guidance/sanity.py        ∇_{z_t} g sanity check, timing, VRAM
  guidance/strength.py      λ selection (deployable oracle-free / oracle-assisted)
  models/                   oracle (Skywork VL reward, Qwen yes-logit), text embeddings, DINOv2
  evaluation/               recovery metrics, prompt bootstrap, tilt ESS/KL, energy / sliced-W1 / marginal / diversity
scripts/00 … 12             pipeline steps (below), setup_server.sh, run_pilot.sh, synthetic_dry_run.py
tests/                      CPU unit tests
```

Plan → code map

| Plan | Code |
| --- | --- |
| §1 `q* ∝ p_FM exp(β z(R*))`, global z | `data/normalization.py`, `evaluation/tilt.py` |
| §1 Flow Map + FMRG, no Euler substitute | `guidance/fmrg_bridge.py` (calls FMRG `sample_reward_guided` unmodified) |
| §2 B0–B5, O1, O2, per-prompt linear | `mixers/base.py`, `training/trainer.py` (`PerPromptLinear`), `scripts/05`, `scripts/06` |
| §3.1 family split, lock | `data/prompts.py`, `scripts/00` |
| §3.2 cache + frozen text embedding | `scripts/01`, `scripts/02`, `models/text_embed.py` |
| §3.3 budgets in unique images | `data/feedback.py`, `scripts/03`, `scripts/04`, `results/feedback_budgets.csv` |
| §4 losses, init A=0, α≈0 | `training/losses.py`, `mixers/base.py` |
| §4.3 gradient sanity | `guidance/sanity.py`, `scripts/07` |
| §5 λ selection (deployable / oracle-assisted) | `guidance/strength.py`, `scripts/08` |
| §6 E0–E5 | `07`, `06`, `06` (budgets), `09`+`10`, `11`, `05 --with_fmrg_default` + controls |
| §7 prompt bootstrap, ESS cutoffs | `evaluation/stats.py`, `scripts/11` |
| §9 artifacts | `data/`, `checkpoints/`, `results/`, `samples/`, `report.md` |

## Server setup

```bash
bash scripts/setup_server.sh          # clone FMRG @ be485ba, conda env, FlowMap LoRAs, FLUX.1-dev (gated), deps
export FMRG_ROOT=$PWD/third_party/fmrg
export FMRG_LORA_PATH=$FMRG_ROOT/checkpoints/flux-flowmap-lora-512
```

Need ~48 GB VRAM (FMRG-J at 512 px with gradient checkpointing; e.g. L40S/A6000/A100). The oracle
(7B) runs in a separate process (`03_score_oracle.py`).

## Pipeline

All scripts take `--config configs/default.yaml --override configs/pilot.yaml --set a.b=c`.

| Step | Command | Gate |
| --- | --- | --- |
| 00 | `00_prepare_prompts.py --sources <geneval.jsonl> <prompts.txt> --hf parti drawbench` | splits locked (hash) |
| 01 | `01_generate_pool.py --split all` (multi-GPU: `--shard i --num_shards n`) | |
| 02 | `02_cache_and_embed.py` | train-pool normalization frozen |
| 07a | `07_sanity.py` | **P0**: parity with FMRG `step_size=0`, valid images, ∇g OK, timing/VRAM |
| 03 | `03_score_oracle.py --role fit` / `val` / `eval` | oracle cost logged per role |
| 04 | `04_build_feedback.py` | oracle z from TRAIN labels only |
| 05 | `05_train_mixers.py --regime both [--with_fmrg_default]` | **P1**: B4/B5 finite val loss |
| 06 | `06_eval_recovery.py` | **P2**: O1/O2 vs B4 + shuffle controls (go/no-go) |
| 07b | `07_sanity.py --methods B1 B4 B5 O1 O2` | ∇g for every trained mixer |
| 08 | `01 --kind reference --split val --n_seeds 64`, `02 --skip_embed`, `08_select_strength.py` | λ locked on VAL |
| 09 | `09_generate_guided.py` | matched prompts/seeds/cost |
| 10 | `03 --role guided`, `10_eval_guided.py [--export_geneval]` | **P3** |
| 11 | `01 --kind reference --tilt_prompts --n_seeds 512`, `02 --skip_embed`, `03 --role reference --split test`, `09 --tilt_prompts --n_seeds 64`, `03 --role guided`, `11_eval_tilt.py` | **P4** |
| 12 | `12_report.py` → `report.md` | |

`bash scripts/run_pilot.sh` runs the whole pilot; `STEPS="05 06" bash scripts/run_pilot.sh` runs a subset.

## Protocol decisions baked into the code

* **p_FM = the exact sampler of every guided run with strength 0** (FMRG `sample_reward_guided`,
  defaults from FMRG README NFE-5 FMRG-J: 16-step schedule, early stop 4, 2 unguided tail steps, `flow_map1`).
  The pool uses a batched replica of FMRG's `step_size=0` branch; `07_sanity.py` checks parity
  (or use `01 --exact_fmrg_path`).
* **Warm-up particles disabled** (`warmup_particles=1`): they are reward-based particle selection
  (Best-of-N), which would confound the single-trajectory / tilt comparison. Ablate separately.
* **Matched noise**: initial latents are drawn on CPU from the seed → identical for every method/GPU.
* **Mixer outputs are in oracle z-units** (value regime target = z(R*)); preference mixers are
  calibrated with `score_scale = σ_Gumbel` (PL-optimal utilities are z/σ), so β = 1 means the same thing
  for every method. λ (FMRG `step_size`) is selected separately.
* **B1/B3 get only a unit calibration** (scale/bias) — their guidance direction is untrained. With
  `grad_norm_mode=normalize` the direction is all that matters for FMRG; the scale only matters for the tilt.
* **Budgets count unique oracle-scored images**; value and preference orders are nested prefixes;
  the fit labeling plan is the union of both regimes at the max budget.
* **Leakage guards**: oracle labels live in one file per role; the trainer can only read `fit`/`val`,
  and each label's prompt must be in the matching split; mixed oracle configs (hash) are refused.
* **Controls** (O1/O2): train-time prompt-level shuffle, constant (dropped) embedding, test-time shuffle.
* **λ selection**: grid on val prompts, rule = argmin mean energy distance (DINOv2) to the g-tilted
  (deployable) or oracle-tilted (oracle-assisted) val reference; ties → smaller λ; locked in
  `results/locked_strengths.json`; `09` refuses to run without a lock.

## Assumptions to verify on the server (plan §10)

1. FMRG commit / 512-px LoRA / diffusers version work together (`07_sanity.py` parity + images).
2. Surrogates are differentiable end-to-end in the real pipeline (`07_sanity.py` gradient checks); the bank
   never goes through PIL/uint8.
3. **Oracle template**: `oracle.question_template/answer_template` in the config is a reasonable default,
   *not* MARTINI's; replace it with the paper's if available **before** labeling (it is hashed into every label).
4. `transformers` API drift (`get_image_features` returning ModelOutput is handled; TRL value-head output tuple).
5. Text embedding: `clip_pooled` (real CLIP-L pooler output used by FLUX) by default; `t5_masked_mean` is an ablation.

## Local (CPU) checks

```bash
python -m pytest -q                         # unit tests
python scripts/synthetic_dry_run.py --fast  # fake 00-03 with a known prompt-dependent oracle, real 04→05→06→12
```

The synthetic oracle is deliberately prompt-dependent, so O1/O2 should beat B4 and the shuffle controls
should hurt them there — it validates plumbing only, not any claim about FLUX.
