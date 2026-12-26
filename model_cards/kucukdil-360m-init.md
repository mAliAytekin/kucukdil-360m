---
language:
- tr
- en
license: other
license_name: bilge-community-1.0
license_link: LICENSE
base_model: HuggingFaceTB/SmolLM2-360M
library_name: transformers
tags:
- turkish
- tokenizer-transfer
- vocabulary-adaptation
---

<!-- TODO before publishing: replace <user> below. -->

# kucukdil-360m-init: SmolLM2-360M with a Turkish vocabulary, untrained starting point

> **Built with Bilge** — [https://bilge.gov.tr/license](https://bilge.gov.tr/license)
>
> This model is derived from Bilge-embedding-1B, developed by TÜBİTAK BİLGEM.

This is SmolLM2-360M right after its tokenizer was swapped for a Turkish one, before any training. **It is not a usable model on its own.** It is weaker than the original SmolLM2 in both Turkish and English. It is released as a starting point for your own Turkish continued pretraining.

The trained version is [<user>/kucukdil-360m](https://huggingface.co/<user>/kucukdil-360m).

This model is not made, endorsed, tested or certified by TÜBİTAK or TÜBİTAK BİLGEM. It is derived from [BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) and is distributed under that model's license, bilge-community-1.0 (see `LICENSE`, `NOTICE` and `TRADEMARK.md`). The license includes an acceptable-use policy. Models you train from this one must follow the same license, including its naming and attribution terms.

## How it was made

- **Tokenizer.** The BİLGE tokenizer is pruned to 49,152 tokens, the size of SmolLM2's vocabulary. Turkish text needs 1.64 tokens per word, against 3.80 with SmolLM2's own tokenizer.
- **Shared tokens.** About 15,400 tokens exist in both vocabularies and keep their SmolLM2 embeddings.
- **New tokens.** Each of the other tokens gets a sparsemax-weighted mix of the SmolLM2 embeddings of its 50 nearest shared tokens. Nearness is measured in the input-embedding space of Bilge-embedding-1B.
- **Transformer body.** Unchanged from SmolLM2-360M.

## Training it further

The tokenizer starts every input with `<|end_of_text|>` (id 1). Separate documents with the same token in your training data. The paper's recipe:

- First 10% of steps: freeze the transformer body and train only the embeddings.
- AdamW with betas (0.9, 0.95) and peak learning rate 1×10⁻³ for embeddings and 2×10⁻⁴ for the body.
- 3% warm-up, then cosine decay to 10% of the peak.
- 10% English replay.

## Scores before training

| BPB TR ↓ | TurBLiMP | HellaSwag-TR | ARC-TR | PIQA-TR | Belebele-TR | BPB EN ↓ | ARC-EN | PIQA-EN | Belebele-EN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2.875 | .527 | .237 | .237 | .498 | .224 | 1.163 | .329 | .625 | .332 |

For comparison, the original SmolLM2-360M has Turkish BPB 1.774 and English BPB 0.778.

## Changes to Bilge files

The following was derived from Bilge-embedding-1B and changed:

- **`tokenizer.json`, `tokenizer_config.json`:** derived from Bilge's tokenizer. The vocabulary is pruned from about 144k to 49,152 tokens, and only merges whose parts and result survive are kept. Inputs start with `<|end_of_text|>` instead of `<|begin_of_text|>`, and the tokenizer class is set to `PreTrainedTokenizerFast`.
- **Embedding matrix in `model.safetensors`:** the input embeddings of Bilge-embedding-1B were used only to choose and weight neighbours for the new tokens' initial embeddings. Bilge's weights are not copied into this model.

## Links

- Code: https://github.com/<user>/kucukdil-360m
- Paper: <arXiv link>
