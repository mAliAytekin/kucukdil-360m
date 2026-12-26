# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

A controlled experiment. The tokenizer of Bilge-embedding-1B (TÜBİTAK BİLGEM), pruned to 49,152 tokens, is transferred to SmolLM2-360M, a model that saw almost no Turkish. The new token embeddings are initialised from Bilge's embedding space. Turkish performance is measured before and after continued pretraining (CPT).

The repository is published as `github.com/mAliAytekin/kucukdil-360m`. The models are on Hugging Face as `mAliAytekin/kucukdil-360m`, `-baseline` and `-init`. The local folder name (`slm-bilge-tokenizer`) is historical. So is the Google Drive folder `MyDrive/slm-bilge-tokenizer`, which the notebook uses: do not rename it.

## Layout

| Path | Role |
| --- | --- |
| `kucukdil.ipynb` | The whole experiment, run top to bottom in Colab (A100 80 GB). Turkish comments and identifiers. Source of truth for every number. |
| `results/` | Per-arm JSON scores with per-item results (`ornek`, `agirlik`), plus the CSV tables and `egriler.png`. `eski_bos/` holds the v1 scores from before the start-token fix (paper Appendix A). |
| `scripts/prepare_hf.py` | Builds `hf/<repo>/` release folders from `models/`. Stdlib only. |
| `model_cards/` | The README of each Hugging Face release. `prepare_hf.py` copies them. |
| `third_party/bilge/` | Bilge's LICENSE, NOTICE and TRADEMARK.md, copied into the Bilge-derived releases. |
| `PROMPT.md` | A Turkish prompt that rebuilds the project from scratch. |
| `models/`, `tokenizers/`, `hf/`, `olds/` | Git-ignored. `models/` holds three fp32 checkpoints (B_500mb, C_bilge, D_bilge_esit_hesap) copied from Drive. `olds/` holds superseded notebooks. |

Training and evaluation run only in Colab; there is no local training environment. Local work means analysis of `results/`, release prep and docs.

## Arm names

| Paper | Files | Meaning |
| --- | --- | --- |
| A | `A` | SmolLM2-360M, no training |
| B | `B_500mb[_s1,_s2]` | Original tokenizer, CPT on 500 MB Turkish + 10% English replay (239.5M tokens, 7,309 steps) |
| C | `C_bilge`, `C_fvt`, `C_rastgele`, `C_focus` | Tokenizer swapped and embeddings initialised; no training |
| D-text | `D_bilge_500mb[_s1,_s2]` | C_bilge + CPT on the same 500 MB (fewer tokens) |
| D-compute | `D_bilge_esit_hesap[_s1,_s2]` | C_bilge + CPT on B's token count (1,137 MB Turkish). Main claim: D-compute beats B. |
| D-repeat | `D_bilge_tekrarli` | The same 500 MB repeated until it reaches B's token count |
| D-random / D-FOCUS | `D_rastgele_esit_hesap`, `D_focus_esit_hesap` | Control initialisations, equal compute |
| — | `*_50mb` | Pilot without English replay; not comparable |

## Invariants: do not break these

- **Start token.** The Bilge tokenizer has bos=0 (`<|begin_of_text|>`) and eos=1 (`<|end_of_text|>`); SmolLM2 has bos=eos=0. Training separates documents with EOS only, so BOS never appears in training. Evaluation (v2, `OLCUM_SURUMU = 2`) starts every input with EOS. The released tokenizers prepend EOS for the same reason.
- **Never upload from `models/`.** The raw tokenizers there prepend BOS id 0 and use the transformers-5-only class `TokenizersBackend`. Always run `python3 scripts/prepare_hf.py` and upload from `hf/`. The user does all uploads.
- **Data split.** FineWeb-2 tur_Latn documents 0–15,000 are used for pruning frequency counts, and documents 15,000–16,000 are the BPB test set. Training starts after document 20,000. FineWeb-Edu documents 0–500 are the English test set, 500–5,000 are used for counts, and replay starts after document 5,000.
- **Comparisons use tokenizer-independent measures.** BPB divides by bytes, multiple-choice tasks use `acc_norm` (log-probability per byte), and TurBLiMP is scored length-matched (7 phenomena, 4,680 pairs). Never compare per-token perplexity across tokenizers.
- **Significance.** Paired item bootstrap with 2,000 resamples. Seeds are averaged per item. The paper reports 80 tests (8 comparisons × 10 measures); the notebook computes 6 comparisons, and the paper adds B vs D-random and B vs D-FOCUS.
- **Bilge's remote code is never run.** Never set `trust_remote_code` and never use a `modeling_*.py` from the Bilge repo. Download only config, tokenizer and safetensors files.
- **Secrets.** No token ever goes in code or output. In Colab, read the Hugging Face token from Colab Secrets (`HF_TOKEN` or `HF`).

## Licensing and naming

- Code: MIT (`LICENSE`).
- `kucukdil-360m-baseline`: Apache-2.0, inherited from SmolLM2.
- `kucukdil-360m` and `-init` are derived from Bilge-embedding-1B and fall under `bilge-community-1.0`, which is Apache-2.0 plus additional terms. Each Bilge-derived release must:
  - begin its name with the user's own name. "Bilge" may appear only in secondary position, and never as a `Bilge-` prefix or in the official version scheme. The prefix is `kucukdil`;
  - show "Built with Bilge" + https://bilge.gov.tr/license prominently. Use the block from TRADEMARK.md;
  - never state or imply endorsement by TÜBİTAK;
  - include Bilge's LICENSE and NOTICE and a list of modified files. `prepare_hf.py` does this.
- Re-check https://bilge.gov.tr/license before any new release; TÜBİTAK may update the policy.

## Common tasks

- **Regenerate the release folders:** `python3 scripts/prepare_hf.py`. Then upload with `hf upload mAliAytekin/<repo> hf/<repo>`; the user runs this.
- **Change a number in the README or a card:** recompute it from `results/*.json` or `results/ozet_tablosu.csv`. Never type numbers from memory. Seed-0 numbers belong in the model cards; 3-seed means belong in the README and the paper.
- **Recompute a comparison:** load the per-item `ornek` arrays of both arms, average them over the common seeds, and use `bootstrap_fark` from notebook section 10.
- **After arXiv:** add the paper link and a citation section to the README and the three model cards (they say "forthcoming on arXiv" for now), then rerun `prepare_hf.py` and re-upload the cards.

## Writing

- The user writes in Turkish and is not an ML specialist. Reply in plain Turkish, explain new concepts with concrete examples, and ask before multi-hour Colab runs.
- Notebook comments and markdown are Turkish. README, model cards and scripts are English, and the README ends with a Turkish summary.
- State claims only as strongly as the results support. ARC-TR and Belebele-TR are near chance. "Bilge > FOCUS > random" holds for BPB, HellaSwag-TR and ARC-TR, not for every measure. At equal text, D leads on five of six Turkish measures; TurBLiMP favours B.
