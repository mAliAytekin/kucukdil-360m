# kucukdil-360m

Code and results for the paper *Borrowing a Turkish model's vocabulary: tokenizer and embedding transfer to SmolLM2-360M*. *(Türkçe özet aşağıda.)*

SmolLM2-360M was trained with almost no Turkish. Its tokenizer splits Turkish into 3.80 tokens per word. We give it the tokenizer of Bilge (TÜBİTAK BİLGEM), pruned to SmolLM2's vocabulary size of 49,152 tokens. The new token embeddings are borrowed from [Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B). We then compare this model with plain continued pretraining under the original tokenizer, with the same number of training tokens and steps.

**Main result.** Both models train on 239.5M tokens. The transferred model beats the original-tokenizer baseline on all six Turkish measures. Results are means over three seeds; every difference is significant in an item-level paired bootstrap without multiple-comparison correction (p ≤ 0.025). On raw TurBLiMP accuracy over all pairs, the baseline leads (0.898 vs 0.889); the table uses the length-matched subset.

| Model | BPB TR ↓ | TurBLiMP | HellaSwag-TR | ARC-TR | PIQA-TR | Belebele-TR | BPB EN ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-360M (original) | 1.774 | .525 | .338 | .255 | .506 | .311 | **0.778** |
| Continued pretraining, original tokenizer | 1.082 | .874 | .404 | .234 | .551 | .293 | 1.050 |
| **Tokenizer + embedding transfer** | **1.015** | **.886** | **.467** | **.289** | **.592** | **.323** | 0.924 |

The control arms point to where the gain comes from:

- **With random new embeddings, the transfer shows no significant Turkish gain.** No Turkish measure differs significantly from the baseline.
- **The Turkish gain depends on how the new embeddings are initialised.** Bilge-space initialisation beats FOCUS-style fastText initialisation on four of six Turkish measures. fastText recovers part of the gain; random initialisation shows none.
- **Transferred models lose less English.** The rise in English BPB is roughly halved with every initialisation. We cannot fully separate the cause: under the same token budget the transferred arms also see more English replay tokens (about 11% of training tokens vs about 5%, estimated), and their body is frozen for the first 10% of steps.

## Repository

| Path | Contents |
| --- | --- |
| `kucukdil.ipynb` | The whole experiment in one notebook: data, tokenizer pruning, embedding initialisation, training, evaluation, statistics. Comments are in Turkish. |
| `results/` | Scores of every run (`<arm>.json`, `<arm>_s1.json`, `<arm>_s2.json` for seeds 1 and 2) and the tables and figure used in the paper. |
| `results/eski_bos/` | Scores of the transferred runs before the start-token fix (paper, Appendix A). |
| `scripts/prepare_hf.py` | Builds the Hugging Face release folders from the trained models. |
| `model_cards/` | Model cards of the released models. |
| `third_party/bilge/` | License, NOTICE and naming policy of Bilge-embedding-1B, copied into the Bilge-derived releases. |
| `PROMPT.md` | A prompt (in Turkish) that rebuilds the whole project with an AI coding agent. |
| `CLAUDE.md` | Working notes for Claude Code: invariants, arm names, licensing rules. |
| `LICENSE` | MIT license for the code. |

**Files in `results/`:**

| File | Contents |
| --- | --- |
| `ozet_tablosu.csv` | Summary table: mean score of every arm on every measure. |
| `karsilastirmalar.csv` | Paired bootstrap comparisons (8 comparisons × 10 measures = 80 tests): difference, 95% interval, p-value. |
| `egitim_maliyeti.csv` | Text, tokens, steps and A100 minutes per training run. |
| `baslangic_duzeltmesi.csv` | Score change from the start-token fix, per run. |
| `egriler.png` | Held-out BPB during training. These curves were measured before the start-token fix. |

Each `<arm>.json` holds per-item scores (`ornek`), so every comparison can be recomputed.

**Arm names in files and in the paper:**

| File name | Paper | What it is |
| --- | --- | --- |
| `A` | A | Original SmolLM2-360M |
| `C_bilge`, `C_focus`, `C_rastgele`, `C_fvt` | C | Pruned Bilge tokenizer + new embeddings, untrained |
| `B_500mb` | B | Original tokenizer, 500 MB Turkish |
| `D_bilge_500mb` | D-text | Transfer, same 500 MB text as B |
| `D_bilge_esit_hesap` | D-compute | Transfer, same token count as B (primary comparison) |
| `D_bilge_tekrarli` | D-repeat | Transfer, B's 500 MB read 2.24 times |
| `D_rastgele_esit_hesap` | D-random | Transfer with random new embeddings |
| `D_focus_esit_hesap` | D-FOCUS | Transfer with fastText-based embeddings |
| `*_50mb` | — | 50 MB pilot without English replay; not comparable to the main arms |

## Reproducing

The notebook runs on Google Colab with an A100 80 GB GPU.

1. Add your Hugging Face token to Colab Secrets as `HF_TOKEN`.
2. Open `kucukdil.ipynb` in Colab and run it from top to bottom.

All files go to `MyDrive/slm-bilge-tokenizer` on Google Drive. A finished step is skipped on a re-run, so a lost session loses nothing.

All runs together need about 14 A100 hours of training, plus evaluation. Outside Colab, set `PROJE_KLASORU` to a working folder.

The notebook downloads only the config, tokenizer and weights of Bilge-embedding-1B. It never runs that repository's code.

**Data.** The data split is fixed and comes from fixed document ranges of public datasets:

- **Turkish**, [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) `tur_Latn`:
    - documents 0–15,000 for token counting;
    - documents 15,000–16,000 held out for evaluation;
    - training from document 20,000.
- **English**, [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) `sample-10BT`:
    - documents 0–500 held out;
    - documents 500–5,000 for counting;
    - replay from document 5,000.

**Benchmarks:** [HellaSwag-TR](https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR), [ARC-Challenge-TR](https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR), [PIQA-TR](https://huggingface.co/datasets/BILGEM-AI/PIQA-TR), [TurBLiMP](https://huggingface.co/datasets/juletxara/turblimp) and [Belebele](https://huggingface.co/datasets/facebook/belebele).

## Released models

| Model | What it is |
| --- | --- |
| [`mAliAytekin/kucukdil-360m`](https://huggingface.co/mAliAytekin/kucukdil-360m) | Main model: tokenizer and embedding transfer + continued pretraining (D-compute, seed 0) |
| [`mAliAytekin/kucukdil-360m-baseline`](https://huggingface.co/mAliAytekin/kucukdil-360m-baseline) | Baseline: continued pretraining with the original tokenizer (B, seed 0) |
| [`mAliAytekin/kucukdil-360m-init`](https://huggingface.co/mAliAytekin/kucukdil-360m-init) | Untrained starting point after the tokenizer swap (C-Bilge) |

In the released tokenizers, every input starts with the document separator the model saw in training. Take the models from Hugging Face, not from the notebook's raw output; `scripts/prepare_hf.py` explains the difference.

## License

- **Code** (the notebook and `scripts/`): [MIT](LICENSE).
- **Baseline model:** Apache-2.0, like SmolLM2.
- **Models with the pruned Bilge tokenizer** (`kucukdil-360m`, `kucukdil-360m-init`): derived from Bilge-embedding-1B and distributed under its license, bilge-community-1.0. That license is Apache-2.0 with additional terms on naming, attribution, endorsement and acceptable use.

> **Built with Bilge** — [https://bilge.gov.tr/license](https://bilge.gov.tr/license)
>
> The models above are derived from Bilge-embedding-1B, developed by TÜBİTAK BİLGEM.

This project is not affiliated with, endorsed, tested or certified by TÜBİTAK or TÜBİTAK BİLGEM.

`third_party/bilge/` holds Bilge-embedding-1B's `LICENSE`, `NOTICE` and `TRADEMARK.md` (naming policy), as published in December 2026. `scripts/prepare_hf.py` copies them into each Bilge-derived release, as Apache-2.0 §4 requires. TÜBİTAK may update the naming policy at [bilge.gov.tr/license](https://bilge.gov.tr/license); check it before a new release.

## Paper

The paper is forthcoming on arXiv. A link and a citation entry will be added here once it is out.

---

## Türkçe özet

Bu depo, Türkçeyi çok az görmüş SmolLM2-360M modeline TÜBİTAK BİLGEM'in Bilge belirteçleyicisini aktaran deneyin kodunu ve sonuçlarını içerir. Belirteçleyici 49.152 belirtece budandı. Yeni belirteçlerin gömmeleri Bilge-embedding-1B'den ödünç alındı.

Aynı eğitim bütçesinde (aynı belirteç ve adım sayısı) aktarılan model, kendi belirteçleyicisiyle eğitilen modeli altı Türkçe ölçümün hepsinde geçer. Kontrol kollarına göre Türkçe kazanç büyük ölçüde yeni gömmelerin başlatılma biçimine bağlıdır: rastgele gömmelerle anlamlı bir kazanç görülmez. Aktarılan modellerde İngilizce BPB artışı da yaklaşık yarıya iner; bunun nedeni kesin olarak ayrılamadı.

Deneyin tamamı `kucukdil.ipynb` defterindedir ve Türkçe açıklamalıdır. Defter Colab'da A100 ile baştan sona çalıştırılır.
