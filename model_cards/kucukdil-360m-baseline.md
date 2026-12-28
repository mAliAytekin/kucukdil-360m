---
language:
- tr
- en
license: apache-2.0
base_model: HuggingFaceTB/SmolLM2-360M
datasets:
- HuggingFaceFW/fineweb-2
- HuggingFaceFW/fineweb-edu
library_name: transformers
pipeline_tag: text-generation
tags:
- turkish
- continued-pretraining
- baseline
---

<!-- TODO after arXiv: add the paper link and a citation section. -->

# kucukdil-360m-baseline: SmolLM2-360M, Turkish continued pretraining (baseline)

This is SmolLM2-360M trained further on Turkish text with its own tokenizer. It is the baseline of the paper *Borrowing a Turkish model's vocabulary: tokenizer and embedding transfer to SmolLM2-360M*. Use it to compare against [mAliAytekin/kucukdil-360m](https://huggingface.co/mAliAytekin/kucukdil-360m), which received the same training after a tokenizer swap.

It is a small base model for research. It is not instruction-tuned and not meant for chat.

## How it was made

- **Tokenizer and embeddings:** unchanged from SmolLM2-360M. Turkish text needs 3.80 tokens per word.
- **Data:** 500 MB of Turkish FineWeb-2 (239.5M tokens), with 10% English FineWeb-Edu replay.
- **Training:** 7,309 steps of 32 × 1,024 tokens. AdamW with peak learning rate 2×10⁻⁴ for the body and 1×10⁻³ for embeddings, 3% warm-up and cosine decay. The run took 83 minutes on one A100 80 GB.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "mAliAytekin/kucukdil-360m-baseline"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

inputs = tok("Türkiye'nin en uzun nehri", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=40, do_sample=True, top_p=0.9)
print(tok.decode(out[0], skip_special_tokens=True))
```

The tokenizer starts every input with `<|endoftext|>` (id 0). That is the document separator the model saw in training, and the paper's evaluation used it too. The original SmolLM2 tokenizer adds no start token; this copy differs from it only in that respect.

## Results

All scores are from model log-probabilities. Multiple-choice tasks use acc_norm: log-likelihood divided by the answer's length in bytes. BPB is bits per UTF-8 byte on held-out web text; lower is better.

| Model | BPB TR ↓ | TurBLiMP | HellaSwag-TR | ARC-TR | PIQA-TR | Belebele-TR | BPB EN ↓ | ARC-EN | PIQA-EN | Belebele-EN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-360M (original) | 1.774 | .525 | .338 | .255 | .506 | .311 | **0.778** | **.369** | **.725** | **.400** |
| **This model** | 1.082 | .872 | .407 | .230 | .554 | .296 | 1.051 | .305 | .639 | .324 |
| Tokenizer-transfer model | **1.015** | **.889** | **.470** | **.293** | **.587** | **.326** | 0.924 | .329 | .669 | .349 |

These are the scores of this checkpoint (seed 0). The paper reports means over three seeds.

## Limitations

- **Small and briefly trained.** Generated text is often repetitive or wrong.
- **English got worse.** Turkish training reduced English more than in the tokenizer-transfer model.
- **Benchmarks.** ARC-TR and PIQA-TR are translations; ARC-TR was translated automatically. HellaSwag-TR is built from Turkish source texts, with distractors written by a language model. ARC-TR and Belebele-TR stay close to chance (0.25).

## Links

- Code, data split and all results: https://github.com/mAliAytekin/kucukdil-360m
- Paper: forthcoming on arXiv
