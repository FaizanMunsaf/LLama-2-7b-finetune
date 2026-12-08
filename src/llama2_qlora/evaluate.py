"""Evaluate a LoRA adapter against its base model on the held-out split.

Reports
- perplexity on the held-out rows, base model vs base + adapter
- a few greedy generations before vs after fine-tuning

and writes ``eval_report.json`` and ``eval_report.md`` to ``--output-dir``.

Example::

    python -m llama2_qlora.evaluate --adapter results/Llama-2-7b-chat-finetune-test
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import torch

from .config import Config, load_config
from .data import load_splits, parse_llama2_text
from .infer import generate, load_for_inference


@torch.no_grad()
def perplexity(model, tokenizer, texts: list[str], max_length: int = 1024) -> float:
    """Token-weighted perplexity of ``texts`` (every token after BOS is scored)."""
    total_nll, total_tokens = 0.0, 0
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        n_predicted = enc["input_ids"].shape[1] - 1
        if n_predicted <= 0:
            continue
        loss = model(**enc, labels=enc["input_ids"]).loss
        total_nll += loss.item() * n_predicted
        total_tokens += n_predicted
    if total_tokens == 0:
        raise ValueError("No tokens to score")
    return math.exp(total_nll / total_tokens)


def _adapter_off(model):
    return model.disable_adapter() if hasattr(model, "disable_adapter") else nullcontext()


def evaluate(
    cfg: Config,
    adapter: str | None,
    output_dir: str | Path = "reports",
    num_samples: int = 3,
    max_new_tokens: int = 128,
    raw_dataset=None,
    model_and_tokenizer=None,
) -> dict:
    _, test_ds = load_splits(cfg.data, raw_dataset)
    if test_ds is None or len(test_ds) == 0:
        raise SystemExit(
            "No held-out split: set data.test_size > 0 (and train with the same value) "
            "so evaluation runs on rows the adapter never saw."
        )
    texts = list(test_ds["text"])
    model, tokenizer = model_and_tokenizer or load_for_inference(cfg, adapter)
    max_len = cfg.train.max_seq_length

    with _adapter_off(model):
        base_ppl = perplexity(model, tokenizer, texts, max_len)
    tuned_ppl = perplexity(model, tokenizer, texts, max_len) if adapter else None

    samples = []
    for text in texts[:num_samples]:
        user, reference, system = parse_llama2_text(text)
        with _adapter_off(model):
            before = generate(model, tokenizer, user, system, max_new_tokens)
        after = generate(model, tokenizer, user, system, max_new_tokens) if adapter else None
        samples.append({"prompt": user, "reference": reference, "base": before, "finetuned": after})

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": cfg.model.base_model,
        "adapter": adapter,
        "dataset": cfg.data.dataset_name,
        "held_out_rows": len(texts),
        "test_size": cfg.data.test_size,
        "seed": cfg.data.seed,
        "perplexity": {"base": base_ppl, "finetuned": tuned_ppl},
        "samples": samples,
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_report.json").write_text(json.dumps(report, indent=2))
    (out / "eval_report.md").write_text(to_markdown(report))
    print(f"Base perplexity: {base_ppl:.3f}  Fine-tuned: {tuned_ppl if tuned_ppl else 'n/a'}")
    print(f"Report written to {out / 'eval_report.md'}")
    return report


def to_markdown(report: dict) -> str:
    ppl = report["perplexity"]
    tuned = f"{ppl['finetuned']:.3f}" if ppl["finetuned"] is not None else "n/a"
    lines = [
        "# Evaluation report",
        "",
        f"- Created (UTC): {report['created_utc']}",
        f"- Base model: `{report['base_model']}`",
        f"- Adapter: `{report['adapter']}`",
        f"- Dataset: `{report['dataset']}`, held-out rows: {report['held_out_rows']} "
        f"(test_size={report['test_size']}, seed={report['seed']})",
        "",
        "| Model | Held-out perplexity |",
        "|---|---|",
        f"| Base | {ppl['base']:.3f} |",
        f"| Base + LoRA adapter | {tuned} |",
        "",
        "## Sample generations (greedy)",
    ]
    for i, s in enumerate(report["samples"], 1):
        lines += [
            "",
            f"### {i}. {s['prompt']}",
            "",
            f"**Reference:** {s['reference']}",
            "",
            f"**Base:** {s['base']}",
            "",
            f"**Fine-tuned:** {s['finetuned'] if s['finetuned'] is not None else 'n/a'}",
        ]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate base vs fine-tuned model.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    p.add_argument("--adapter", default=None, help="LoRA adapter dir to compare against base")
    p.add_argument("--output-dir", default="reports")
    p.add_argument("--num-samples", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--no-4bit", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.no_4bit:
        cfg.quant.load_in_4bit = False
    evaluate(cfg, args.adapter, args.output_dir, args.num_samples, args.max_new_tokens)


if __name__ == "__main__":
    main()
