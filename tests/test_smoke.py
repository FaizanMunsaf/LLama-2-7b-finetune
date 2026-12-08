"""CPU smoke test: 2 training steps on a tiny random Llama, then evaluate + infer.

Downloads hf-internal-testing/tiny-random-LlamaForCausalLM (a few MB). Skipped when offline.
"""

import json

import pytest

from llama2_qlora.config import load_config

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def tiny_available():
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(TINY)
    except Exception as exc:  # offline, rate limited, etc.
        pytest.skip(f"cannot download {TINY}: {exc}")


def tiny_cfg(tmp_path, jsonl):
    return load_config(
        None,
        [
            f"model.base_model={TINY}",
            "model.new_model=tiny-adapter",
            f"data.dataset_name={jsonl}",
            "data.test_size=0.2",
            "lora.r=4",
            "lora.alpha=8",
            "quant.load_in_4bit=false",
            f"train.output_dir={tmp_path / 'out'}",
            "train.max_steps=2",
            "train.per_device_train_batch_size=2",
            "train.logging_steps=1",
            "train.gradient_checkpointing=false",
            "train.optim=adamw_torch",
            "train.report_to=none",
            "train.max_seq_length=64",
        ],
    )


def test_train_two_steps_then_evaluate_and_infer(tmp_path, sample_jsonl, tiny_available):
    from llama2_qlora.evaluate import evaluate
    from llama2_qlora.infer import generate, load_for_inference
    from llama2_qlora.train import train

    cfg = tiny_cfg(tmp_path, sample_jsonl)
    adapter_dir = train(cfg)

    assert (adapter_dir / "adapter_config.json").exists()
    assert (adapter_dir / "adapter_model.safetensors").exists()
    log = json.loads((adapter_dir / "training_log.json").read_text())
    assert log["global_step"] == 2
    assert any("loss" in entry for entry in log["log_history"])

    model, tok = load_for_inference(cfg, str(adapter_dir))
    out = generate(model, tok, "Is lunch included?", max_new_tokens=5)
    assert isinstance(out, str)

    report = evaluate(
        cfg,
        str(adapter_dir),
        tmp_path / "reports",
        num_samples=1,
        max_new_tokens=5,
        model_and_tokenizer=(model, tok),
    )
    assert report["held_out_rows"] == 2
    assert report["perplexity"]["base"] > 0 and report["perplexity"]["finetuned"] > 0
    assert (tmp_path / "reports" / "eval_report.md").exists()
