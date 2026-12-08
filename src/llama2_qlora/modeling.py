"""Model and tokenizer loading shared by train, infer and evaluate."""

from __future__ import annotations

import os

import torch

from .config import Config


def hf_token() -> str | None:
    """Hugging Face token from the environment only (never from config files)."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def resolve_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown torch dtype {name!r}")
    return dtype


def use_4bit(cfg: Config) -> bool:
    """4-bit needs CUDA + bitsandbytes; otherwise fall back to full precision."""
    if not cfg.quant.load_in_4bit:
        return False
    if not torch.cuda.is_available():
        print("[warn] CUDA not available: loading the model without 4-bit quantization.")
        return False
    return True


def bnb_config(cfg: Config):
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.quant.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=resolve_dtype(cfg.quant.bnb_4bit_compute_dtype),
        bnb_4bit_use_double_quant=cfg.quant.bnb_4bit_use_double_quant,
    )


def device_map(cfg: Config):
    if not torch.cuda.is_available():
        return None
    if cfg.model.device_map == "auto":
        return {"": 0}  # whole model on GPU 0, as in the notebook
    return cfg.model.device_map


def load_tokenizer(cfg: Config, name: str | None = None):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        name or cfg.model.base_model,
        token=hf_token(),
        trust_remote_code=cfg.model.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # avoids fp16 overflow issues during training
    return tokenizer


def load_base_model(cfg: Config, for_training: bool = True):
    from transformers import AutoModelForCausalLM

    kwargs = {
        "token": hf_token(),
        "trust_remote_code": cfg.model.trust_remote_code,
        "device_map": device_map(cfg),
    }
    if use_4bit(cfg):
        kwargs["quantization_config"] = bnb_config(cfg)
        kwargs["torch_dtype"] = resolve_dtype(cfg.quant.bnb_4bit_compute_dtype)
    model = AutoModelForCausalLM.from_pretrained(cfg.model.base_model, **kwargs)
    if for_training:
        model.config.use_cache = False
        model.config.pretraining_tp = 1
    return model
