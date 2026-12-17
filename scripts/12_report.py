"""Step 12 - assemble report.md from results/*.csv with the pre-registered go/no-go checks.

    python scripts/12_report.py --override configs/pilot.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from martini_flux.config import REPO_ROOT, add_config_args, config_from_args
from martini_flux.pipeline import Ctx
from martini_flux.utils import git_commit, read_json


def _md(df: pd.DataFrame | None, cols: list[str] | None = None, fmt: str = "{:.4f}") -> str:
    if df is None or not len(df):
        return "_(not available yet)_\n"
    d = df[[c for c in (cols or df.columns) if c in df.columns]].copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else fmt.format(v))
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in d.itertuples(index=False))


def _read(ctx: Ctx, name: str) -> pd.DataFrame | None:
    p = ctx.results(name)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if "variant" in df:
        df["variant"] = df["variant"].fillna("")      # "" (main run) is read back as NaN
    return df


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--out", default=str(REPO_ROOT / "report.md"))
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)
    g = cfg["guided"]
    L = [f"# MARTINI → FLUX T2I — report\n\ncode commit `{git_commit()}` · guidance g: regime "
         f"`{g['regime']}`, budget {g['budget']}, mixer seed {g['mixer_seed']} · FMRG mode "
         f"`{cfg['fmrg']['primary_mode']}` · λ protocol `{cfg['fmrg']['strength_selection']}`\n"]

    # P0
    L.append("## P0 — sampler / gradient sanity\n")
    sp = ctx.results("sanity.json")
    if sp.exists():
        s = read_json(sp)
        L.append(_md(pd.DataFrame(s.get("parity", [])), ["prompt", "max_abs_diff_vs_fmrg",
                                                         "max_abs_diff_batch_vs_single", "finite", "sec_per_image"]))
        L.append(_md(pd.DataFrame(s.get("gradient", [])), ["mixer", "prompt", "passed", "grad_norm",
                                                           "step_seconds", "peak_vram_gb"]))
    else:
        L.append("_(run scripts/07_sanity.py)_\n")

    L.append("## Oracle feedback budgets (unique oracle-scored images)\n")
    L.append(_md(_read(ctx, "feedback_budgets.csv"), fmt="{:.2f}"))
    L.append(_md(_read(ctx, "oracle_cost.csv"), fmt="{:.1f}"))

    # E1/E2
    rec = _read(ctx, "reward_recovery.csv")
    L.append("## E1/E2 — reward recovery on held-out prompts\n")
    eff = _read(ctx, "sample_efficiency.csv")
    if eff is not None:
        for regime in ("value", "preference"):
            sub = eff[(eff["regime"] == regime) & (eff["variant"].fillna("") == "")]
            L.append(f"### {regime}\n")
            L.append(_md(sub, ["method", "budget", "mse_z_mean", "mse_z_std", "pcc_mean", "pcc_std",
                               "pairwise_acc_within_prompt_mean", "pl_nll_mean", "mse_z_count"]))
    L.append("### Prompt-conditioning controls\n")
    if rec is not None:
        ctl = rec[rec["method"].isin(["O1", "O2"])]
        agg = ctl.groupby(["regime", "budget", "method", "variant"], dropna=False)[
            ["mse_z", "pcc", "pairwise_acc_within_prompt", "pl_nll"]].mean().reset_index()
        L.append(_md(agg))
    L.append("### Per-prompt linear (needs labels of each test prompt — not zero-shot)\n")
    L.append(_md(_read(ctx, "per_prompt_control.csv")))

    # go / no-go
    L.append("## Go / no-go (pre-registered)\n")
    checks = []
    if rec is not None:
        base = rec[(rec["regime"] == g["regime"]) & (rec["budget"] == int(g["budget"]))]
        m = base.groupby(["method", "variant"], dropna=False)["pcc"].mean()
        get = lambda k, v="": m.get((k, v), float("nan"))
        for o in ("O1", "O2"):
            checks.append(f"- {o} vs B4 (held-out PCC): {get(o):.4f} vs {get('B4'):.4f} → "
                          f"{'better' if get(o) > get('B4') else 'NOT better'}")
            for v in ("testshuffle", "trainshuffle", "drop"):
                checks.append(f"  - {o}/{v}: PCC {get(o, v):.4f} "
                              f"({'drop vs normal ✓' if get(o, v) < get(o) else 'no drop ✗ → prompt info not used'})")
    paired = _read(ctx, "guided_paired.csv")
    if paired is not None:
        for _, r in paired[paired["vs"] == "B4"].iterrows():
            checks.append(f"- guided oracle z {r['method']} − B4: {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]")
    checks.append("- If recovery improves but guided results do not: inspect ∇g, FMRG mode, λ and reward "
                  "hacking (reward-marginal overshoot in E4); do not merge the two claims.")
    L.append("\n".join(checks) + "\n")

    L.append("## E3 — guided generation (matched prompts / seeds)\n")
    L.append(_md(_read(ctx, "guided_eval.csv")))
    L.append(_md(paired))
    L.append("## E4 — oracle-tilt fidelity (all ESS cutoffs)\n")
    L.append(_md(_read(ctx, "distribution_summary.csv")))
    lock = ctx.results("locked_strengths.json")
    if lock.exists():
        L.append("## Locked strengths\n")
        L.append(_md(pd.DataFrame([{"method": k, "strength": v["strength"], "protocol": v["protocol"],
                                    "reference": v.get("reference_kind")} for k, v in read_json(lock).items()])))
    Path(args.out).write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
