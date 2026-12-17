"""Guidance-strength (lambda) selection on VALIDATION prompts, rule fixed in advance.

deployable       criterion = energy distance (DINOv2) between guided samples of g and the
                 *g-tilted* unguided val pool, weights ∝ exp(beta g(x)).  No oracle used.
oracle_assisted  same distance but to the *oracle-tilted* val reference, weights ∝
                 exp(beta z(R*)).  Upper bound / sensitivity only.

Never select lambda on test prompts.  Rule: argmin of the mean per-prompt criterion,
ties -> smaller lambda.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation.distribution import energy_distance
from ..evaluation.tilt import ess, sn_weights


def tilt_reference_weights(scores: np.ndarray, beta: float) -> tuple[np.ndarray, float]:
    w = sn_weights(beta * np.asarray(scores, float))
    return w, ess(w)


def strength_criterion(guided_feats: np.ndarray, ref_feats: np.ndarray, ref_scores: np.ndarray,
                       beta: float) -> dict:
    w, e = tilt_reference_weights(ref_scores, beta)
    return {"energy": energy_distance(guided_feats, ref_feats, None, w), "ref_ess": e,
            "ref_ess_frac": e / len(ref_scores)}


def select_strength(records: pd.DataFrame, criterion: str = "energy") -> dict:
    """records: rows (strength, prompt_id, <criterion>).  Returns the locked choice."""
    agg = records.groupby("strength")[criterion].agg(["mean", "std", "count"]).reset_index()
    best = agg.sort_values(["mean", "strength"]).iloc[0]
    return {"strength": float(best["strength"]), "criterion": criterion,
            "table": agg.to_dict(orient="records")}
