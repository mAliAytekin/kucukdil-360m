---
language:
- tr
- en
license: other
license_name: bilge-community-1.0
license_link: LICENSE
base_model: HuggingFaceTB/SmolLM2-360M
datasets:
- HuggingFaceFW/fineweb-2
- HuggingFaceFW/fineweb-edu
library_name: transformers
pipeline_tag: text-generation
tags:
- turkish
- tokenizer-transfer
- vocabulary-adaptation
- continued-pretraining
---

<!-- TODO before publishing: replace the citation below. -->

# kucukdil-360m: SmolLM2-360M with a Turkish vocabulary

> **Built with Bilge** — [https://bilge.gov.tr/license](https://bilge.gov.tr/license)
>
> This model is derived from Bilge-embedding-1B, developed by TÜBİTAK BİLGEM.

This is SmolLM2-360M with its tokenizer replaced by a Turkish one. The new token embeddings are initialised from a Turkish model, and the model is then trained further on Turkish text. It is the main model of the paper *Borrowing a Turkish model's vocabulary: tokenizer and embedding transfer to SmolLM2-360M*.

It is a small base model for research. It is not instruction-tuned and not meant for chat.

This model is not made, endorsed, tested or certified by TÜBİTAK or TÜBİTAK BİLGEM. Its outputs are not statements of TÜBİTAK or TÜBİTAK BİLGEM. It is derived from [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) and is distributed under that model's license, bilge-community-1.0 (see `LICENSE`, `NOTICE` and `TRADEMARK.md`). The license includes an acceptable-use policy.

## How it was made

1. **Tokenizer.** The BİLGE tokenizer (byte-level BPE, about 144k tokens) is pruned to 49,152 tokens, the size of SmolLM2's vocabulary. The parameter count is therefore unchanged. Turkish text needs 1.64 tokens per word, against 3.80 with SmolLM2's own tokenizer.
2. **Embeddings.** About 15,400 tokens exist in both vocabularies and keep their SmolLM2 embeddings. Each of the other tokens gets a sparsemax-weighted mix of the SmolLM2 embeddings of its 50 nearest shared tokens. Nearness is measured in the input-embedding space of Bilge-embedding-1B. This is FOCUS-style initialisation with a Turkish model's embeddings in place of fastText vectors.
3. **Continued pretraining.** 239.5M tokens (7,309 steps of 32 × 1,024 tokens) of Turkish FineWeb-2, with 10% English FineWeb-Edu replay. The transformer body is frozen for the first 10% of steps. The run took 78 minutes on one A100 80 GB.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "mAliAytekin/kucukdil-360m"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

inputs = tok("Türkiye'nin en uzun nehri", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=40, do_sample=True, top_p=0.9)
print(tok.decode(out[0], skip_special_tokens=True))
```

The tokenizer starts every input with `<|end_of_text|>` (id 1). That is the document separator the model saw in training. Do not add `<|begin_of_text|>` (id 0): the model never saw it.

## Results

All scores are from model log-probabilities. Multiple-choice tasks use acc_norm: log-likelihood divided by the answer's length in bytes. BPB is bits per UTF-8 byte on held-out web text; lower is better. TurBLiMP covers only pairs whose two sentences have the same byte length.

| Model | BPB TR ↓ | TurBLiMP | HellaSwag-TR | ARC-TR | PIQA-TR | Belebele-TR |
| --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-360M (original) | 1.774 | .525 | .338 | .255 | .506 | .311 |
| Same training, original tokenizer ([baseline](https://huggingface.co/mAliAytekin/kucukdil-360m-baseline)) | 1.082 | .872 | .407 | .230 | .554 | .296 |
| **This model** | **1.015** | **.889** | **.470** | **.293** | **.587** | **.326** |

| Model | BPB EN ↓ | ARC-EN | PIQA-EN | Belebele-EN |
| --- | --- | --- | --- | --- |
| SmolLM2-360M (original) | **0.778** | **.369** | **.725** | **.400** |
| Baseline | 1.051 | .305 | .639 | .324 |
| **This model** | 0.924 | .329 | .669 | .349 |

These are the scores of this checkpoint (seed 0). The paper reports means over three seeds and paired bootstrap tests. At equal compute this model beats the baseline on all six Turkish measures, and it loses about half as much English.

## Limitations

- **Small and briefly trained.** Generated text is often repetitive or wrong. Do not rely on it for facts.
- **English got worse.** English is still weaker than in the original SmolLM2, even with 10% English replay.
- **Translated benchmarks.** HellaSwag-TR, ARC-TR and PIQA-TR are translations. ARC-TR and Belebele-TR stay close to chance (0.25).
- **Web data.** The training text is filtered web data and carries its biases.

## Changes to Bilge files

The following was derived from Bilge-embedding-1B and changed:

- **`tokenizer.json`, `tokenizer_config.json`:** derived from Bilge's tokenizer. The vocabulary is pruned from about 144k to 49,152 tokens, and only merges whose parts and result survive are kept. Inputs start with `<|end_of_text|>` instead of `<|begin_of_text|>`, and the tokenizer class is set to `PreTrainedTokenizerFast`.
- **Embedding matrix in `model.safetensors`:** the input embeddings of Bilge-embedding-1B were used only to choose and weight neighbours for the new tokens' initial embeddings. Bilge's weights are not copied into this model; the embeddings were then trained further.

## Links

- Code, data split and all results: https://github.com/mAliAytekin/kucukdil-360m
- Paper: <arXiv link>
- Untrained starting point (after the tokenizer swap, before training): [mAliAytekin/kucukdil-360m-init](https://huggingface.co/mAliAytekin/kucukdil-360m-init)

## Citation

```bibtex
@misc{<key>,
  title  = {Borrowing a Turkish model's vocabulary: tokenizer and embedding transfer to SmolLM2-360M},
  author = {<authors>},
  year   = {<year>},
  note   = {<arXiv id>}
}
```
