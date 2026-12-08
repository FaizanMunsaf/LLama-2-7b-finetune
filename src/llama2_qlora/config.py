"""Typed configuration for the QLoRA pipeline.

Defaults mirror the original 2023 Colab notebook so a run with
``configs/default.yaml`` reproduces that setup. Every field can be changed in
YAML or on the command line with ``--set section.field=value``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    base_model: str = "meta-llama/Llama-2-7b-chat-hf"
    # Name used for the saved LoRA adapter folder (and the Hub repo if pushed).
    new_model: str = "Llama-2-7b-chat-finetune-test"
    # "auto" puts the whole model on GPU 0 when CUDA is available (as the notebook did).
    device_map: str = "auto"
    trust_remote_code: bool = False


@dataclass
class DataConfig:
    dataset_name: str = "mrzaid/bootcamp_qna"
    # A local .json/.jsonl path also works in dataset_name.
    split: str = "train"
    text_field: str = "text"
    # Used only when the dataset has separate question/answer columns.
    question_field: str = "question"
    answer_field: str = "answer"
    system_prompt: str | None = None
    # Fraction held out for evaluate.py. The 2023 notebook trained on all rows (0.0).
    test_size: float = 0.1
    seed: int = 42


@dataclass
class LoraSettings:
    r: int = 64
    alpha: int = 16
    dropout: float = 0.1
    bias: str = "none"
    # None = PEFT's default for the architecture (q_proj, v_proj for Llama), as in the notebook.
    target_modules: list[str] | None = None


@dataclass
class QuantConfig:
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_use_double_quant: bool = False


@dataclass
class TrainConfig:
    output_dir: str = "./results"
    num_train_epochs: float = 15
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = True
    max_grad_norm: float = 0.3
    learning_rate: float = 2e-4
    weight_decay: float = 0.001
    optim: str = "paged_adamw_32bit"
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    group_by_length: bool = True
    save_steps: int = 0
    logging_steps: int = 25
    fp16: bool = False
    bf16: bool = False
    # The notebook left this unset; TRL 0.4.7 then defaulted to 1024.
    max_seq_length: int = 1024
    packing: bool = False
    report_to: str = "tensorboard"
    seed: int = 42


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    quant: QuantConfig = field(default_factory=QuantConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls, values: dict[str, Any]):
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        default = getattr(cls(), name)
        if is_dataclass(default) and isinstance(value, dict):
            kwargs[name] = _build(type(default), value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _parse_scalar(text: str) -> Any:
    # YAML parsing gives ints, floats, bools, null and lists for free.
    return yaml.safe_load(text)


def apply_overrides(config: Config, overrides: list[str] | None) -> Config:
    """Apply ``section.field=value`` overrides, e.g. ``train.max_steps=10``."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like section.field=value, got {item!r}")
        key, raw = item.split("=", 1)
        parts = key.strip().split(".")
        if len(parts) != 2:
            raise ValueError(f"Override key must be section.field, got {key!r}")
        section_name, field_name = parts
        section = getattr(config, section_name, None)
        if section is None or not is_dataclass(section):
            raise ValueError(f"Unknown config section {section_name!r}")
        if field_name not in {f.name for f in fields(section)}:
            raise ValueError(f"Unknown field {field_name!r} in section {section_name!r}")
        setattr(section, field_name, _parse_scalar(raw))
    return config


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load a YAML config (missing keys fall back to defaults) and apply overrides."""
    values: dict[str, Any] = {}
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            values = yaml.safe_load(fh) or {}
        if not isinstance(values, dict):
            raise ValueError(f"Config file {path} must contain a mapping at the top level")
    config = _build(Config, values)
    return apply_overrides(config, overrides)
