"""QLoRA supervised fine-tuning of a Llama 2 chat model.

Example::

    python -m llama2_qlora.train --config configs/default.yaml
    python -m llama2_qlora.train --config configs/default.yaml --set train.max_steps=50
    python -m llama2_qlora.train --config configs/default.yaml --merge --push-to-hub you/repo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config, load_config
from .data import load_splits
from .modeling import hf_token, load_base_model, load_tokenizer, use_4bit


def build_lora_config(cfg: Config):
    from peft import LoraConfig

    return LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        bias=cfg.lora.bias,
        target_modules=cfg.lora.target_modules,
        task_type="CAUSAL_LM",
    )


def build_sft_config(cfg: Config, has_eval: bool = False):
    from trl import SFTConfig

    t = cfg.train
    return SFTConfig(
        output_dir=t.output_dir,
        num_train_epochs=t.num_train_epochs,
        max_steps=t.max_steps,
        per_device_train_batch_size=t.per_device_train_batch_size,
        per_device_eval_batch_size=t.per_device_eval_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        gradient_checkpointing=t.gradient_checkpointing,
        max_grad_norm=t.max_grad_norm,
        learning_rate=t.learning_rate,
        weight_decay=t.weight_decay,
        optim=t.optim,
        lr_scheduler_type=t.lr_scheduler_type,
        warmup_ratio=t.warmup_ratio,
        group_by_length=t.group_by_length,
        save_strategy="no" if t.save_steps == 0 else "steps",
        save_steps=t.save_steps if t.save_steps > 0 else 500,
        logging_steps=t.logging_steps,
        eval_strategy="epoch" if has_eval else "no",
        fp16=t.fp16,
        bf16=t.bf16,
        report_to=t.report_to,
        seed=t.seed,
        dataset_text_field="text",
        max_seq_length=t.max_seq_length,
        packing=t.packing,
    )


def train(cfg: Config, raw_dataset=None) -> Path:
    """Run SFT with a LoRA adapter and return the adapter directory."""
    from trl import SFTTrainer

    if not use_4bit(cfg) and cfg.train.optim.startswith("paged_"):
        # paged optimizers come from bitsandbytes and need CUDA
        print(f"[warn] {cfg.train.optim} needs CUDA; using adamw_torch instead.")
        cfg.train.optim = "adamw_torch"

    train_ds, eval_ds = load_splits(cfg.data, raw_dataset)
    print(f"Train rows: {len(train_ds)}  Held-out rows: {len(eval_ds) if eval_ds else 0}")

    tokenizer = load_tokenizer(cfg)
    model = load_base_model(cfg, for_training=True)

    trainer = SFTTrainer(
        model=model,
        args=build_sft_config(cfg, has_eval=eval_ds is not None),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=build_lora_config(cfg),
    )
    trainer.model.print_trainable_parameters()
    result = trainer.train()

    adapter_dir = Path(cfg.train.output_dir) / cfg.model.new_model
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    log = {
        "train_runtime_s": result.metrics.get("train_runtime"),
        "train_loss": result.metrics.get("train_loss"),
        "global_step": result.global_step,
        "log_history": trainer.state.log_history,
        "config": cfg.to_dict(),
    }
    (adapter_dir / "training_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(f"Adapter saved to {adapter_dir}")
    return adapter_dir


def merge_and_push(cfg: Config, adapter_dir: Path, push_repo: str | None = None) -> Path:
    """Merge LoRA weights into a full-precision copy of the base model.

    Merging needs the base model in fp16 (not 4-bit), so it uses ~14 GB of RAM/VRAM
    for a 7B model. Pushing needs ``HF_TOKEN`` in the environment.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        cfg.model.base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True,
        token=hf_token(),
    )
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    tokenizer = load_tokenizer(cfg)
    merged_dir = Path(cfg.train.output_dir) / f"{cfg.model.new_model}-merged"
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    print(f"Merged model saved to {merged_dir}")

    if push_repo:
        token = hf_token()
        if not token:
            raise SystemExit("--push-to-hub needs HF_TOKEN in the environment (see .env.example)")
        merged.push_to_hub(push_repo, token=token, private=True)
        tokenizer.push_to_hub(push_repo, token=token, private=True)
        print(f"Pushed merged model to https://huggingface.co/{push_repo} (private)")
    return merged_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="QLoRA fine-tune a Llama 2 chat model.")
    p.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="SECTION.FIELD=VALUE",
        help="Override a config value, e.g. --set train.max_steps=10 (repeatable)",
    )
    p.add_argument("--no-4bit", action="store_true", help="Load the base model in full precision")
    p.add_argument("--merge", action="store_true", help="Merge the adapter into the base model")
    p.add_argument(
        "--push-to-hub",
        metavar="REPO_ID",
        default=None,
        help="After --merge, push the merged model to this private Hub repo (needs HF_TOKEN)",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.push_to_hub and not args.merge:
        raise SystemExit("--push-to-hub requires --merge")
    cfg = load_config(args.config, args.overrides)
    if args.no_4bit:
        cfg.quant.load_in_4bit = False
    adapter_dir = train(cfg)
    if args.merge:
        merge_and_push(cfg, adapter_dir, args.push_to_hub)


if __name__ == "__main__":
    main()
