"""Dataset loading and Llama 2 chat prompt formatting.

Llama 2 chat format (one turn)::

    <s>[INST] <<SYS>>
    {system}
    <</SYS>>

    {user} [/INST] {answer} </s>

The tokenizer adds ``<s>`` (BOS) itself, so the strings built here leave it out
by default to avoid a double BOS token.
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import DataConfig

B_INST, E_INST = "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"
BOS, EOS = "<s>", "</s>"

_PAIR_RE = re.compile(
    r"^\s*(?:<s>)?\s*\[INST\]\s*(?P<user>.*?)\s*\[/INST\]\s*(?P<answer>.*?)\s*(?:</s>)?\s*$",
    re.DOTALL,
)
_SYS_RE = re.compile(r"^<<SYS>>\s*(?P<system>.*?)\s*<</SYS>>\s*(?P<user>.*)$", re.DOTALL)


def build_prompt(user: str, system: str | None = None, include_bos: bool = False) -> str:
    """Prompt for generation: everything up to and including ``[/INST]``."""
    user = user.strip()
    if system:
        user = f"{B_SYS}{system.strip()}{E_SYS}{user}"
    prefix = BOS if include_bos else ""
    return f"{prefix}{B_INST} {user} {E_INST}"


def format_example(
    user: str, answer: str, system: str | None = None, include_bos: bool = False
) -> str:
    """Full training string: prompt + answer + EOS."""
    return f"{build_prompt(user, system, include_bos)} {answer.strip()} {EOS}"


def parse_llama2_text(text: str) -> tuple[str, str, str | None]:
    """Split an already formatted ``<s>[INST] q [/INST] a</s>`` row into parts.

    Returns ``(user, answer, system)``. Raises ``ValueError`` if the text does not
    follow the single-turn Llama 2 format.
    """
    match = _PAIR_RE.match(text)
    if not match:
        raise ValueError(f"Not a single-turn Llama 2 chat example: {text[:80]!r}")
    user, answer = match.group("user"), match.group("answer")
    system = None
    sys_match = _SYS_RE.match(user)
    if sys_match:
        system, user = sys_match.group("system"), sys_match.group("user")
    return user.strip(), answer.strip(), system


def to_training_text(row: dict, cfg: DataConfig) -> str:
    """Normalise one dataset row to a Llama 2 chat training string."""
    if cfg.text_field in row and row[cfg.text_field]:
        user, answer, system = parse_llama2_text(row[cfg.text_field])
        return format_example(user, answer, system or cfg.system_prompt)
    if cfg.question_field in row and cfg.answer_field in row:
        return format_example(row[cfg.question_field], row[cfg.answer_field], cfg.system_prompt)
    raise KeyError(
        f"Row has neither {cfg.text_field!r} nor {cfg.question_field!r}/{cfg.answer_field!r}"
    )


def load_raw_dataset(cfg: DataConfig):
    from datasets import load_dataset

    path = Path(cfg.dataset_name)
    if path.suffix in {".json", ".jsonl"} and path.exists():
        return load_dataset("json", data_files=str(path), split="train")
    return load_dataset(cfg.dataset_name, split=cfg.split)


def load_splits(cfg: DataConfig, raw=None):
    """Return ``(train, test)`` datasets with a single ``text`` column.

    ``test`` is ``None`` when ``cfg.test_size`` is 0 (the notebook setup).
    """
    raw = raw if raw is not None else load_raw_dataset(cfg)
    formatted = raw.map(
        lambda row: {"text": to_training_text(row, cfg)},
        remove_columns=raw.column_names,
    )
    if cfg.test_size and cfg.test_size > 0:
        split = formatted.train_test_split(test_size=cfg.test_size, seed=cfg.seed)
        return split["train"], split["test"]
    return formatted, None
