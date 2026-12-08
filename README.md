# Llama-2-7B QLoRA fine-tuning

**Fine-tune `meta-llama/Llama-2-7b-chat-hf` on a custom Q&A dataset with QLoRA on a single 16 GB GPU, as a small tested Python package with train, inference and evaluation CLIs.**

[![CI](https://github.com/FaizanMunsaf/LLama-2-7b-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/FaizanMunsaf/LLama-2-7b-finetune/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FaizanMunsaf/LLama-2-7b-finetune/blob/master/notebooks/llama2_7b_qlora_finetune.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging_Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-FF6F00)
![TRL](https://img.shields.io/badge/TRL-SFTTrainer-333333)
![bitsandbytes](https://img.shields.io/badge/bitsandbytes-4--bit_NF4-555555)

**What is QLoRA?** The frozen base model is loaded in 4-bit (NF4) to cut its memory by about 4x, and only small low-rank adapter matrices (LoRA) are trained on top of it. That lets a 7B model be fine-tuned on one free-tier Colab T4 instead of a multi-GPU server.

## Pipeline

```mermaid
flowchart LR
    A["Dataset<br/>mrzaid/bootcamp_qna"] --> B["Llama 2 chat template<br/>[INST] q [/INST] a"]
    B --> C["Base model in 4-bit NF4<br/>+ LoRA adapters (r=64)"]
    C --> D["Supervised fine-tuning<br/>TRL SFTTrainer"]
    D --> E["LoRA adapter<br/>(optional merge + push)"]
    E --> F["evaluate.py<br/>held-out perplexity,<br/>before/after samples"]
    E --> G["infer.py<br/>chat CLI"]
```

## Quickstart

### Option 1: Colab (the original notebook)

Click the **Open in Colab** badge, pick a GPU runtime (T4 is enough), set `HF_TOKEN`, and run the cells in order. The notebook pins the 2023 library versions it was run with.

### Option 2: Local GPU (the package)

```bash
git clone https://github.com/FaizanMunsaf/LLama-2-7b-finetune.git
cd LLama-2-7b-finetune
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

cp .env.example .env            # put your Hugging Face token in it
export $(grep -v '^#' .env | xargs)

python -m llama2_qlora.train --config configs/default.yaml           # or: make train
python -m llama2_qlora.evaluate --adapter results/Llama-2-7b-chat-finetune-test   # make eval
python -m llama2_qlora.infer --adapter results/Llama-2-7b-chat-finetune-test \
    --prompt "Will I need to bring my own laptop?"                    # make infer
```

Llama 2 is a gated model: accept Meta's license on its Hugging Face page first. The token is read only from the `HF_TOKEN` environment variable, never from config files.

Useful flags:

| Flag | What it does |
|---|---|
| `--set section.field=value` | Override any config value, e.g. `--set train.max_steps=50 --set train.bf16=true` |
| `--no-4bit` | Load the base model in full precision (also automatic when no CUDA GPU is found) |
| `--merge` | Merge the adapter into an fp16 copy of the base model (`train.py`) |
| `--push-to-hub you/repo` | With `--merge`, push the merged model to a private Hub repo (needs `HF_TOKEN`) |

## Configuration

`configs/default.yaml` keeps the model, dataset and hyperparameters of the original notebook so results are reproducible. The only addition is a 10% held-out split for evaluation; `configs/notebook_repro.yaml` turns it off to train on all rows exactly like the notebook.

| Setting | Default |
|---|---|
| Base model | `meta-llama/Llama-2-7b-chat-hf` |
| Dataset | [`mrzaid/bootcamp_qna`](https://huggingface.co/datasets/mrzaid/bootcamp_qna), 141 rows, Llama 2 `[INST]` format |
| Quantization | 4-bit NF4, fp16 compute dtype, no double quantization |
| LoRA | r = 64, alpha = 16, dropout = 0.1, bias none, PEFT default target modules (`q_proj`, `v_proj`) |
| Optimizer | `paged_adamw_32bit`, lr 2e-4, cosine schedule, 3% warmup, weight decay 0.001 |
| Batch | 4 per device, gradient accumulation 1, gradient checkpointing on, max grad norm 0.3 |
| Epochs | 15 |
| Max sequence length | 1024 |
| Held-out split | 10% (seed 42), used by `evaluate.py` |

**Swapping the base model.** Set `model.base_model` to another causal LM on the Hub (and usually `lora.target_modules`). `configs/tinyllama_example.yaml` shows this for TinyLlama-1.1B-Chat. That config has not been trained by me, so no results are claimed for it.

## Project structure

```
.
├── configs/
│   ├── default.yaml              # notebook hyperparameters + 10% held-out split
│   ├── notebook_repro.yaml       # exact notebook setup (no held-out split)
│   └── tinyllama_example.yaml    # example of swapping the base model (not run)
├── notebooks/
│   └── llama2_7b_qlora_finetune.ipynb   # original 2023 Colab notebook with its real training log
├── src/llama2_qlora/
│   ├── config.py      # typed dataclass config, YAML loading, --set overrides
│   ├── data.py        # dataset loading + Llama 2 chat prompt template
│   ├── modeling.py    # 4-bit / full-precision model and tokenizer loading
│   ├── train.py       # QLoRA SFT with TRL, saves adapter, optional merge + push
│   ├── infer.py       # base + adapter generation CLI
│   └── evaluate.py    # held-out perplexity + before/after samples -> JSON/Markdown report
├── tests/             # CPU-only pytest suite (prompt format, config, CLI, 2-step smoke train)
├── .github/workflows/ci.yml   # ruff + pytest on CPU
├── Makefile
├── requirements.txt / requirements-dev.txt
└── .env.example
```

## Tests

```bash
pip install -r requirements-dev.txt && pip install -e .
pytest -q        # or: make test
```

The tests run on CPU and never download Llama 2. They check the prompt template, config loading and overrides, and CLI parsing, and run a 2-step training smoke test on [`hf-internal-testing/tiny-random-LlamaForCausalLM`](https://huggingface.co/hf-internal-testing/tiny-random-LlamaForCausalLM) followed by `infer` and `evaluate` (skipped when offline).

## Results

**Original 2023 Colab run** (source: the training-loss table saved in `notebooks/llama2_7b_qlora_finetune.ipynb`, output of the training cell). Llama-2-7b-chat-hf, all 141 rows, 15 epochs, 540 steps, 9 min 45 s on a Colab T4:

| Step | 25 | 100 | 200 | 300 | 400 | 525 |
|---|---|---|---|---|---|---|
| Training loss | 4.134 | 1.185 | 0.516 | 0.304 | 0.211 | 0.177 |

This is **training** loss on a very small dataset, so it shows the model fitting the data, not how well it generalises. The notebook had no held-out set.

One sample generation from the same notebook, prompt `can i comes to pakistan?`:

```
No, the bootcamp is only offered in New York City. We also have other batches in different locations. Let us know if you have any other questions.
```

**Held-out evaluation:** not run yet. Run `python -m llama2_qlora.evaluate --adapter <adapter dir>` after training with `configs/default.yaml` to produce `reports/eval_report.md` and `reports/eval_report.json` (held-out perplexity of base vs fine-tuned, plus sample generations before and after).

## Project status

Personal learning project / prototype (2023). The notebook was trained once on Colab; the `src/` package (2026) restructures the same pipeline into tested, configurable code. The package's full GPU training path has not been re-run since that restructure; only the CPU smoke test is run in CI.

## Credits and licenses

- **Base model:** [Llama 2](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf) by Meta, under the [Llama 2 Community License](https://ai.meta.com/llama/license/) and its Acceptable Use Policy. You must accept the license on Hugging Face to download the weights; fine-tuned adapters and merged models stay subject to it.
- **Dataset:** [`mrzaid/bootcamp_qna`](https://huggingface.co/datasets/mrzaid/bootcamp_qna), MIT license (per its Hugging Face card).
- **Libraries:** Hugging Face [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [TRL](https://github.com/huggingface/trl), [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes), [Accelerate](https://github.com/huggingface/accelerate), [Datasets](https://github.com/huggingface/datasets).
- **Method:** Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (2023); Hu et al., [LoRA](https://arxiv.org/abs/2106.09685) (2021).

My other Llama 2 QLoRA fine-tunes and a T5 question-generation model are on Hugging Face: [huggingface.co/FaizanMunsaf](https://huggingface.co/FaizanMunsaf).
