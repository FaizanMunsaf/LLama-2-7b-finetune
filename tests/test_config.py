import pytest
from conftest import ROOT

from llama2_qlora.config import Config, load_config


def test_default_yaml_matches_notebook_hyperparameters():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.model.base_model == "meta-llama/Llama-2-7b-chat-hf"
    assert cfg.data.dataset_name == "mrzaid/bootcamp_qna"
    assert (cfg.lora.r, cfg.lora.alpha, cfg.lora.dropout) == (64, 16, 0.1)
    assert cfg.lora.target_modules is None
    assert cfg.quant.load_in_4bit and cfg.quant.bnb_4bit_quant_type == "nf4"
    assert cfg.quant.bnb_4bit_compute_dtype == "float16"
    assert not cfg.quant.bnb_4bit_use_double_quant
    t = cfg.train
    assert t.num_train_epochs == 15 and t.learning_rate == pytest.approx(2e-4)
    assert t.per_device_train_batch_size == 4 and t.optim == "paged_adamw_32bit"
    assert t.lr_scheduler_type == "cosine" and t.warmup_ratio == pytest.approx(0.03)
    assert t.max_grad_norm == pytest.approx(0.3) and t.weight_decay == pytest.approx(0.001)


def test_yaml_equals_dataclass_defaults():
    assert load_config(ROOT / "configs" / "default.yaml") == Config()


def test_partial_yaml_keeps_other_defaults():
    cfg = load_config(ROOT / "configs" / "notebook_repro.yaml")
    assert cfg.data.test_size == 0.0
    assert cfg.lora.r == 64


def test_example_config_loads():
    cfg = load_config(ROOT / "configs" / "tinyllama_example.yaml")
    assert cfg.lora.target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]


def test_overrides_are_typed():
    cfg = load_config(None, ["train.max_steps=10", "quant.load_in_4bit=false", "lora.dropout=0.05"])
    assert cfg.train.max_steps == 10
    assert cfg.quant.load_in_4bit is False
    assert cfg.lora.dropout == pytest.approx(0.05)


@pytest.mark.parametrize("bad", ["train.nope=1", "nope.x=1", "train.max_steps", "a.b.c=1"])
def test_bad_overrides_raise(bad):
    with pytest.raises(ValueError):
        load_config(None, [bad])


def test_unknown_yaml_key_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("lora:\n  rank: 8\n")
    with pytest.raises(ValueError):
        load_config(p)
