"""Frozen prompt embedding e(c), computed with FLUX's own text encoders.

kinds
-----
clip_pooled     CLIP-L ``pooler_output`` (the actual pooled vector FLUX feeds to
                its `pooled_projections`), dim 768.
t5_masked_mean  T5-XXL last hidden state, *masked* mean over real tokens
                (FLUX pads to 512 tokens; padding is excluded), dim 4096.

Switching kinds changes the representation -> report as an ablation.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..data.datasets import PromptEmbeddings


@torch.no_grad()
def compute_prompt_embeddings(prompts: list[dict], kind: str, base_model_id: str,
                              revision: str | None = None, device: str = "cuda",
                              batch_size: int = 32, l2_normalize: bool = True,
                              t5_max_length: int = 512, cache_dir: str | None = None
                              ) -> PromptEmbeddings:
    ids = [p["prompt_id"] for p in prompts]
    texts = [p["prompt"] for p in prompts]
    if kind == "clip_pooled":
        from transformers import CLIPTextModel, CLIPTokenizer
        tok = CLIPTokenizer.from_pretrained(base_model_id, subfolder="tokenizer", revision=revision,
                                            cache_dir=cache_dir)
        enc = CLIPTextModel.from_pretrained(base_model_id, subfolder="text_encoder", revision=revision,
                                            torch_dtype=torch.float32, cache_dir=cache_dir).to(device).eval()

        def run(batch):
            t = tok(batch, padding="max_length", max_length=tok.model_max_length, truncation=True,
                    return_tensors="pt").to(device)
            return enc(t.input_ids, output_hidden_states=False).pooler_output.float()
    elif kind == "t5_masked_mean":
        from transformers import T5EncoderModel, T5TokenizerFast
        tok = T5TokenizerFast.from_pretrained(base_model_id, subfolder="tokenizer_2", revision=revision,
                                              cache_dir=cache_dir)
        enc = T5EncoderModel.from_pretrained(base_model_id, subfolder="text_encoder_2", revision=revision,
                                             torch_dtype=torch.bfloat16, cache_dir=cache_dir).to(device).eval()

        def run(batch):
            t = tok(batch, padding="max_length", max_length=t5_max_length, truncation=True,
                    return_tensors="pt").to(device)
            h = enc(t.input_ids, attention_mask=t.attention_mask).last_hidden_state.float()
            m = t.attention_mask.unsqueeze(-1).float()
            return (h * m).sum(1) / m.sum(1).clamp_min(1.0)
    else:
        raise ValueError(f"unknown text embedding kind {kind}")

    out = []
    for i in range(0, len(texts), batch_size):
        e = run(texts[i:i + batch_size])
        out.append((F.normalize(e, dim=-1) if l2_normalize else e).cpu().numpy())
    del enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return PromptEmbeddings(ids, np.concatenate(out, 0).astype(np.float32), kind=kind)
