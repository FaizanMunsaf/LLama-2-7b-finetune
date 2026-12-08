"""Generate answers with the base model plus a trained LoRA adapter.

Example::

    python -m llama2_qlora.infer --adapter results/Llama-2-7b-chat-finetune-test \\
        --prompt "What is the structure of the 5 day bootcamp?"
"""

from __future__ import annotations

import argparse

import torch

from .config import Config, load_config
from .data import build_prompt
from .modeling import load_base_model, load_tokenizer


def load_for_inference(cfg: Config, adapter: str | None):
    tokenizer = load_tokenizer(cfg)
    model = load_base_model(cfg, for_training=False)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate(
    model,
    tokenizer,
    user: str,
    system: str | None = None,
    max_new_tokens: int = 200,
    temperature: float = 0.0,
) -> str:
    prompt = build_prompt(user, system)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    sampling = temperature > 0
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=sampling,
        temperature=temperature if sampling else None,
        top_p=0.9 if sampling else None,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chat with the fine-tuned model.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    p.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for the base model)")
    p.add_argument("--prompt", action="append", required=True, help="User message (repeatable)")
    p.add_argument("--system", default=None, help="Optional system prompt")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy decoding")
    p.add_argument("--no-4bit", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.no_4bit:
        cfg.quant.load_in_4bit = False
    model, tokenizer = load_for_inference(cfg, args.adapter)
    for user in args.prompt:
        answer = generate(
            model,
            tokenizer,
            user,
            args.system or cfg.data.system_prompt,
            args.max_new_tokens,
            args.temperature,
        )
        print(f"### User\n{user}\n\n### Assistant\n{answer}\n")


if __name__ == "__main__":
    main()
