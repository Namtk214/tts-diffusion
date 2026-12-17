"""Oracle reward R*(x, c) -- one fixed VLM for train / val / test.

The oracle configuration (model, revision, templates, pixel budget, extraction rule)
is hashed; every label row carries ``oracle_hash`` and loaders refuse mixed hashes.

skywork_vl_reward   Skywork/Skywork-VL-Reward-7B (Qwen2.5-VL-7B + value head, TRL
                    AutoModelForCausalLMWithValueHead).  Score = value head at the last
                    non-padding token of the fixed (question, answer) conversation.
qwen_vl_yes_logit   (separate experiment only) log P("Yes") - log P("No") of a Qwen-VL
                    instruct model answering the fixed question.
"""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from ..utils import sha256_text


def oracle_hash(ocfg: dict) -> str:
    keys = ("kind", "model_id", "revision", "question_template", "answer_template",
            "answer_has_image", "min_pixels", "max_pixels", "dtype")
    payload = {k: ocfg.get(k) for k in keys}
    payload["extraction"] = {"skywork_vl_reward": "value_head@last_nonpad_token",
                             "qwen_vl_yes_logit": "logP(Yes)-logP(No)@next_token"}.get(ocfg.get("kind"))
    return sha256_text(json.dumps(payload, sort_keys=True))[:16]


def _last_token_index(attention_mask: torch.Tensor) -> torch.Tensor:
    """Index of the last 1 in each row (works for left or right padding)."""
    pos = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return (attention_mask * pos).argmax(dim=-1)


class SkyworkVLRewardOracle:
    def __init__(self, ocfg: dict, device: str = "cuda"):
        from safetensors import safe_open
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from transformers.utils import cached_file
        from trl import AutoModelForCausalLMWithValueHead

        self.cfg = ocfg
        self.hash = oracle_hash(ocfg)
        mid, rev = ocfg["model_id"], ocfg.get("revision")
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[ocfg.get("dtype", "bfloat16")]
        self.processor = AutoProcessor.from_pretrained(mid, revision=rev,
                                                       min_pixels=int(ocfg["min_pixels"]),
                                                       max_pixels=int(ocfg["max_pixels"]))
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, revision=rev, torch_dtype=dtype,
                                                                   device_map=device)
        self.model = AutoModelForCausalLMWithValueHead.from_pretrained(base)
        vfile = cached_file(path_or_repo_id=mid, filename="value_head.safetensors", revision=rev)
        with safe_open(vfile, framework="pt", device="cpu") as f:
            vparams = {k: f.get_tensor(k) for k in f.keys()}
        missing = self.model.load_state_dict(vparams, strict=False)
        if any(k.startswith("v_head") for k in getattr(missing, "missing_keys", [])):
            raise RuntimeError("Skywork value head weights were not loaded")
        self.model.requires_grad_(False)
        self.model.eval()
        self.device = device

    def _messages(self, image: Image.Image, prompt: str) -> list[dict]:
        q = self.cfg["question_template"].format(prompt=prompt)
        a = self.cfg["answer_template"].format(prompt=prompt)
        img = {"type": "image", "image": image}
        if self.cfg.get("answer_has_image", False):
            return [{"role": "user", "content": [{"type": "text", "text": q}]},
                    {"role": "assistant", "content": [img, {"type": "text", "text": a}]}]
        return [{"role": "user", "content": [img, {"type": "text", "text": q}]},
                {"role": "assistant", "content": [{"type": "text", "text": a}]}]

    @torch.no_grad()
    def score(self, images: Sequence[Image.Image], prompts: Sequence[str]) -> np.ndarray:
        from qwen_vl_utils import process_vision_info
        msgs = [self._messages(im.convert("RGB"), p) for im, p in zip(images, prompts)]
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                 for m in msgs]
        image_inputs, video_inputs = process_vision_info(msgs)
        inputs = self.processor(text=texts, images=image_inputs, videos=video_inputs, padding=True,
                                return_tensors="pt").to(self.model.pretrained_model.device)
        out = self.model(**inputs, return_dict=True, use_cache=False)
        values = out[2] if isinstance(out, tuple) else out.value
        idx = _last_token_index(inputs["attention_mask"])
        v = values.gather(dim=-1, index=idx.unsqueeze(-1)).squeeze(-1)
        return v.float().cpu().numpy()


class QwenVLYesLogitOracle:
    """Secondary oracle (separate experiment).  Score = logit of answering 'Yes'."""

    def __init__(self, ocfg: dict, device: str = "cuda"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.cfg = ocfg
        self.hash = oracle_hash(ocfg)
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[ocfg.get("dtype", "bfloat16")]
        self.processor = AutoProcessor.from_pretrained(ocfg["model_id"], revision=ocfg.get("revision"))
        self.model = AutoModelForImageTextToText.from_pretrained(
            ocfg["model_id"], revision=ocfg.get("revision"), torch_dtype=dtype, device_map=device).eval()
        tok = self.processor.tokenizer
        self.yes = tok.encode("Yes", add_special_tokens=False)[0]
        self.no = tok.encode("No", add_special_tokens=False)[0]

    @torch.no_grad()
    def score(self, images, prompts) -> np.ndarray:
        from qwen_vl_utils import process_vision_info
        q = self.cfg["question_template"]
        msgs = [[{"role": "user", "content": [{"type": "image", "image": im.convert("RGB")},
                                              {"type": "text", "text": q.format(prompt=p) +
                                               " Answer Yes or No."}]}] for im, p in zip(images, prompts)]
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in msgs]
        ii, vi = process_vision_info(msgs)
        self.processor.tokenizer.padding_side = "left"
        inputs = self.processor(text=texts, images=ii, videos=vi, padding=True,
                                return_tensors="pt").to(self.model.device)
        logits = self.model(**inputs).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, dim=-1)
        return (lp[:, self.yes] - lp[:, self.no]).cpu().numpy()


def build_oracle(ocfg: dict, device: str = "cuda"):
    kind = ocfg["kind"]
    if kind == "skywork_vl_reward":
        return SkyworkVLRewardOracle(ocfg, device)
    if kind == "qwen_vl_yes_logit":
        return QwenVLYesLogitOracle(ocfg, device)
    raise ValueError(f"unknown oracle kind {kind}")
