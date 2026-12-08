# Llama-2-7B QLoRA fine-tuning notebook

**Fine-tune `meta-llama/Llama-2-7b-chat-hf` on a question-answer dataset with QLoRA (4-bit NF4 + LoRA) on a single free-tier Colab T4 GPU.**

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging_Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-FF6F00)
![bitsandbytes](https://img.shields.io/badge/bitsandbytes-4--bit_NF4-555555)
![TRL](https://img.shields.io/badge/TRL-SFTTrainer-333333)

> The notebook file is named `Meta_llama_2_70b_chat.ipynb`, but the model it trains is **Llama-2-7B-chat**.

## What the notebook does

1. Loads the base model in 4-bit (NF4) with `bitsandbytes`, so a 7B model fits on a 16 GB T4.
2. Attaches LoRA adapters with `peft` and runs supervised fine-tuning with TRL's `SFTTrainer`.
3. Trains on the public instruction dataset [`mrzaid/bootcamp_qna`](https://huggingface.co/datasets/mrzaid/bootcamp_qna) (prompts in Llama-2 `[INST] ... [/INST]` format).
4. Saves the LoRA adapter and runs a quick generation test with a `transformers` pipeline.

## Training setup

| Setting | Value |
|---|---|
| Base model | `meta-llama/Llama-2-7b-chat-hf` |
| Quantization | 4-bit NF4, fp16 compute, no double quantization |
| LoRA | r = 64, alpha = 16, dropout = 0.1, task `CAUSAL_LM` |
| Optimizer | `paged_adamw_32bit`, lr 2e-4, cosine schedule, 3% warmup, weight decay 0.001 |
| Batch | 4 per device, gradient checkpointing on, max grad norm 0.3 |
| Epochs | 15 |
| Hardware | Google Colab T4 |

## Run it

Open the notebook in Google Colab with a GPU runtime and run the cells in order. The first cell pins the library versions used at the time:

```
accelerate==0.21.0 peft==0.4.0 bitsandbytes==0.40.2 transformers==4.31.0 trl==0.4.7
```

Llama-2 is a gated model: accept the license on Hugging Face and put your own access token in `auth_token` (never commit it).

## Related

My other Llama-2 QLoRA fine-tunes and the T5 question-generation model are on Hugging Face: [huggingface.co/FaizanMunsaf](https://huggingface.co/FaizanMunsaf).

## Status

Learning / prototype notebook from 2023. It shows the method; there is no evaluation set or benchmark in it.
