import pytest

from llama2_qlora import evaluate, infer, train


def test_train_parser_defaults():
    args = train.build_parser().parse_args([])
    assert args.config == "configs/default.yaml"
    assert args.overrides == [] and not args.no_4bit and not args.merge
    assert args.push_to_hub is None


def test_train_parser_flags():
    args = train.build_parser().parse_args(
        [
            "--set",
            "train.max_steps=2",
            "--set",
            "lora.r=8",
            "--no-4bit",
            "--merge",
            "--push-to-hub",
            "me/model",
        ]
    )
    assert args.overrides == ["train.max_steps=2", "lora.r=8"]
    assert args.no_4bit and args.merge and args.push_to_hub == "me/model"


def test_push_requires_merge():
    with pytest.raises(SystemExit):
        train.main(["--push-to-hub", "me/model"])


def test_infer_parser_requires_prompt():
    with pytest.raises(SystemExit):
        infer.build_parser().parse_args([])


def test_infer_parser_multiple_prompts():
    args = infer.build_parser().parse_args(["--prompt", "a", "--prompt", "b", "--adapter", "x"])
    assert args.prompt == ["a", "b"] and args.adapter == "x" and args.temperature == 0.0


def test_evaluate_parser():
    args = evaluate.build_parser().parse_args(["--adapter", "x", "--num-samples", "2"])
    assert args.adapter == "x" and args.num_samples == 2 and args.output_dir == "reports"
