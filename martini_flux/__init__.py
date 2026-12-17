"""MARTINI -> FLUX text-to-image reproduction + prompt-conditioned extension."""

__version__ = "0.1.0"

SURROGATE_NAMES = ("hps", "ir", "clip", "pick")
SCORE_COLUMNS = tuple(f"r_{n}" for n in SURROGATE_NAMES)
