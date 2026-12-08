import pytest

from llama2_qlora.config import DataConfig
from llama2_qlora.data import (
    build_prompt,
    format_example,
    load_splits,
    parse_llama2_text,
    to_training_text,
)


def test_build_prompt_without_system():
    assert build_prompt("Hi there") == "[INST] Hi there [/INST]"


def test_build_prompt_with_bos():
    assert build_prompt("Hi", include_bos=True) == "<s>[INST] Hi [/INST]"


def test_build_prompt_with_system():
    expected = "[INST] <<SYS>>\nBe brief.\n<</SYS>>\n\nHi [/INST]"
    assert build_prompt("Hi", system="Be brief.") == expected


def test_format_example_adds_answer_and_eos():
    assert format_example(" Q? ", " A. ") == "[INST] Q? [/INST] A. </s>"


def test_parse_roundtrip_dataset_row():
    row = "<s>[INST] What is the structure? [/INST] Five days, 40 hours.</s>"
    assert parse_llama2_text(row) == ("What is the structure?", "Five days, 40 hours.", None)


def test_parse_with_system_prompt():
    text = format_example("Q?", "A.", system="Sys")
    assert parse_llama2_text(text) == ("Q?", "A.", "Sys")


def test_parse_rejects_other_formats():
    with pytest.raises(ValueError):
        parse_llama2_text("### Question: hi ### Answer: hello")


def test_to_training_text_from_text_field_drops_bos():
    cfg = DataConfig()
    out = to_training_text({"text": "<s>[INST] Q [/INST] A</s>"}, cfg)
    assert out == "[INST] Q [/INST] A </s>"


def test_to_training_text_from_question_answer_columns():
    cfg = DataConfig(system_prompt="Sys")
    out = to_training_text({"question": "Q", "answer": "A"}, cfg)
    assert out.startswith("[INST] <<SYS>>\nSys\n<</SYS>>\n\nQ [/INST] A")


def test_to_training_text_missing_columns():
    with pytest.raises(KeyError):
        to_training_text({"foo": "bar"}, DataConfig())


def test_load_splits_from_local_jsonl(sample_jsonl):
    cfg = DataConfig(dataset_name=str(sample_jsonl), test_size=0.2, seed=0)
    train, test = load_splits(cfg)
    assert len(train) == 8 and len(test) == 2
    assert train.column_names == ["text"]
    assert all(t.startswith("[INST] ") and t.endswith(" </s>") for t in train["text"])


def test_load_splits_no_holdout(sample_jsonl):
    cfg = DataConfig(dataset_name=str(sample_jsonl), test_size=0.0)
    train, test = load_splits(cfg)
    assert len(train) == 10 and test is None
