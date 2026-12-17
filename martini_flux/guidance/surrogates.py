"""Four frozen, differentiable surrogate rewards R(x,c) = [HPS, IR, CLIP, Pick].

Model loading and image preprocessing are taken from FMRG (`fluxfm_sampler_reward`)
so the offline cache and guidance-time scores are computed identically.  Unlike the
FMRG classes (which return a scalar *loss* for batch size 1), this bank returns raw
per-sample scores [B, 4] (higher = better):

    hps  = cos(img, txt)                    (FMRG loss = 1 - hps)
    ir   = standardized ImageReward score   (FMRG loss = 2 - ir)
    clip = logit_scale * cos                (FMRG loss = 100 - clip)
    pick = logit_scale * cos                (FMRG loss = 30 - pick)

The whole path image_01 -> preprocess -> networks is tensor-only (no PIL / numpy /
uint8), so gradients reach the latent during FMRG-J.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import SURROGATE_NAMES


def _feat(x):
    """transformers may return a ModelOutput instead of a tensor (newer versions)."""
    if isinstance(x, torch.Tensor):
        return x
    for k in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(x, k, None)
        if v is not None:
            return v
    raise TypeError(f"cannot extract features from {type(x)}")


class SurrogateBank(nn.Module):
    def __init__(self, fmrg_module, device: str = "cuda", dtype=torch.float32,
                 cache_dir: str | None = None, names=SURROGATE_NAMES, image_size: int = 224):
        super().__init__()
        from transformers import AutoProcessor
        m = fmrg_module
        self.names = tuple(names)
        self.device = device
        self.dtype = dtype
        self.preprocess = m.create_clip_preprocess(image_size)
        cache_dir = cache_dir or m.REWARD_CACHE_DIR
        proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", cache_dir=cache_dir)
        self.clip_tok = getattr(proc, "tokenizer", proc)
        self.models: dict[str, nn.Module] = {}
        if "hps" in self.names:
            self.models["hps"] = m.HPSReward(device=device, dtype=dtype, cache_dir=cache_dir)
        if "ir" in self.names:
            self.models["ir"] = m.ImageRewardReward(device=device, dtype=dtype, cache_dir=cache_dir)
        if "clip" in self.names:
            self.models["clip"] = m.CLIPReward(device=device, dtype=dtype, cache_dir=cache_dir, tokenizer=proc)
        if "pick" in self.names:
            self.models["pick"] = m.PickScoreReward(device=device, dtype=dtype, cache_dir=cache_dir, tokenizer=proc)
        self._txt_cache: dict[tuple[str, str], torch.Tensor] = {}

    # -- text features (prompt only -> cached, no grad) ---------------------------------
    @torch.no_grad()
    def _text(self, name: str, prompts: list[str]) -> torch.Tensor:
        out = []
        for p in prompts:
            key = (name, p)
            if key not in self._txt_cache:
                if name == "hps":
                    mdl = self.models["hps"]
                    t = mdl.model.encode_text(mdl.tokenizer([p]).to(self.device))
                else:
                    mdl = self.models[name].model
                    tok = self.clip_tok([p], return_tensors="pt", padding=True, max_length=77,
                                        truncation=True).to(self.device)
                    t = _feat(mdl.get_text_features(**tok))
                self._txt_cache[key] = F.normalize(t.float(), dim=-1)
            out.append(self._txt_cache[key])
        return torch.cat(out, 0)

    def clear_text_cache(self) -> None:
        self._txt_cache.clear()

    # -- per-model scores --------------------------------------------------------------
    def _hps(self, x, prompts):
        img = F.normalize(self.models["hps"].model.encode_image(x).float(), dim=-1)
        return (img * self._text("hps", prompts)).sum(-1)

    def _clip_like(self, name, x, prompts):
        mdl = self.models[name].model
        img = F.normalize(_feat(mdl.get_image_features(pixel_values=x)).float(), dim=-1)
        return mdl.logit_scale.exp().float() * (img * self._text(name, prompts)).sum(-1)

    def _ir(self, x, prompts):
        rm = self.models["ir"].model
        tin = rm.blip.tokenizer(prompts, padding="max_length", truncation=True, max_length=35,
                                return_tensors="pt").to(self.device)
        emb = rm.blip.visual_encoder(x)
        atts = torch.ones(emb.size()[:-1], dtype=torch.long, device=self.device)
        out = rm.blip.text_encoder(tin.input_ids, attention_mask=tin.attention_mask,
                                   encoder_hidden_states=emb, encoder_attention_mask=atts,
                                   return_dict=True)
        r = rm.mlp(out.last_hidden_state[:, 0, :].to(self.dtype)).squeeze(-1)
        return ((r - rm.mean) / rm.std).float()

    def forward(self, image_01: torch.Tensor, prompts: list[str] | str) -> torch.Tensor:
        """image_01: [B,3,H,W] in [0,1] (differentiable).  Returns raw scores [B, 4]."""
        if isinstance(prompts, str):
            prompts = [prompts] * image_01.shape[0]
        x = self.preprocess(image_01.to(self.device, self.dtype))
        cols = []
        for n in self.names:
            if n == "hps":
                cols.append(self._hps(x, prompts))
            elif n == "ir":
                cols.append(self._ir(x, prompts))
            else:
                cols.append(self._clip_like(n, x, prompts))
        return torch.stack(cols, dim=-1)


def build_surrogates(cfg, device: str = "cuda") -> SurrogateBank:
    from .fmrg_bridge import import_fmrg
    mod = import_fmrg(cfg)
    s = cfg["surrogates"]
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[s.get("dtype", "float32")]
    bank = SurrogateBank(mod, device=device, dtype=dtype, cache_dir=s.get("cache_dir"),
                         names=s.get("names", SURROGATE_NAMES), image_size=int(s.get("image_size", 224)))
    bank.eval()
    return bank


def surrogate_hash(cfg) -> str:
    from ..utils import sha256_text
    import json
    s = cfg["surrogates"]
    return sha256_text(json.dumps({"names": list(s["names"]), "image_size": s.get("image_size", 224),
                                   "dtype": s.get("dtype"), "def": "hps=cos;ir=std;clip,pick=logit*cos",
                                   "preprocess": "fmrg.create_clip_preprocess"}, sort_keys=True))[:16]
