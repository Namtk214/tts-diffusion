"""Reward mixers g(R, e(c)) -> scalar.

All mixers take RAW surrogate scores and apply the frozen train-pool normalization
internally (buffers), so the same module is used for offline fitting and for
differentiable guidance inside FMRG.  Outputs are in oracle z-units when trained
with value loss (target z(R*)); preference-trained mixers carry a `score_scale`
calibration (see training.calibration).
"""

from .base import RewardMixer, build_mixer, load_mixer, save_mixer, MIXER_FAMILIES  # noqa: F401
