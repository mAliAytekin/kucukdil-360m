"""Build upload-ready Hugging Face folders under hf/ from the trained models in models/.

The files in models/ are left untouched. For each release, this script writes hf/<repo>/ with:
  - model.safetensors (hard link, or a copy if linking fails)
  - config.json, generation_config.json, tokenizer.json, tokenizer_config.json, with two fixes:
      1. Every input starts with the end-of-text token, as in training, where documents were
         separated by that token only. The pruned tokenizer would otherwise prepend
         <|begin_of_text|>, which the transferred models never saw (paper, Appendix A).
      2. tokenizer_config.json is rewritten so that both transformers 4.x and 5.x can load it.
  - README.md, copied from model_cards/<repo>.md
  - training_log.jsonl, if the run logged one
  - for models derived from Bilge-embedding-1B (bilge-community-1.0, an Apache-2.0 base with
    additional terms): LICENSE and TRADEMARK.md, copies of that license and its naming policy, and
    NOTICE, which holds Bilge's own NOTICE text (from third_party/bilge/NOTICE) followed by the
    attribution and change notice below

Usage (from the repository root, standard library only):
    python scripts/prepare_hf.py
Then upload one folder per repository, e.g.:
    hf upload mAliAytekin/kucukdil-360m hf/kucukdil-360m
"""
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# repo name -> (trained model folder, start token the model saw before every document, derived from Bilge)
RELEASES = {
    "kucukdil-360m": ("models/D_bilge_esit_hesap", "<|end_of_text|>", True),
    "kucukdil-360m-init": ("models/C_bilge", "<|end_of_text|>", True),
    "kucukdil-360m-baseline": ("models/B_500mb", "<|endoftext|>", False),
}

BILGE_DIR = ROOT / "third_party" / "bilge"
OUR_NOTICE = """\
Built with Bilge - https://bilge.gov.tr/license

This model is derived from Bilge-embedding-1B, developed by TÜBİTAK BİLGEM. It is distributed under
bilge-community-1.0 (see LICENSE). It is not an official Tübitak Bilge release and is not endorsed,
tested or certified by TÜBİTAK or TÜBİTAK BİLGEM.

Modified files:
- tokenizer.json, tokenizer_config.json: derived from the Bilge-embedding-1B tokenizer. The
  vocabulary was pruned to 49,152 tokens, inputs start with <|end_of_text|> instead of
  <|begin_of_text|>, and the tokenizer class was set to PreTrainedTokenizerFast.
- model.safetensors: the Bilge-embedding-1B input embeddings were used to choose and weight the
  neighbours that initialise new token embeddings; no Bilge weights are copied.

The rest of the model is based on HuggingFaceTB/SmolLM2-360M (Apache-2.0).
"""


def write_bilge_license(out):
    shutil.copy2(BILGE_DIR / "LICENSE", out / "LICENSE")
    if (BILGE_DIR / "TRADEMARK.md").exists():  # naming policy; part of the license, referenced by NOTICE
        shutil.copy2(BILGE_DIR / "TRADEMARK.md", out / "TRADEMARK.md")
    else:
        print("  warning: third_party/bilge/TRADEMARK.md is missing")
    upstream = BILGE_DIR / "NOTICE"
    parts = []
    if upstream.exists():
        parts.append("Notices from BILGEM-AI/Bilge-embedding-1B:\n\n" + upstream.read_text().strip() + "\n")
    else:
        print("  warning: third_party/bilge/NOTICE is missing; its text must be added before publishing")
    parts.append(OUR_NOTICE)
    (out / "NOTICE").write_text(("\n" + "-" * 72 + "\n\n").join(parts))


def start_template(tok):
    return {
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": tok, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [
            {"SpecialToken": {"id": tok, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": tok, "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}},
        ],
        "special_tokens": {tok: {"id": tok, "ids": None, "tokens": [tok]}},
    }


def fix_tokenizer_json(src, dst, start_tok):
    tj = json.load(open(src))
    start_id = next(t["id"] for t in tj["added_tokens"] if t["content"] == start_tok)
    tmpl = start_template(start_tok)
    tmpl["special_tokens"][start_tok]["ids"] = [start_id]
    pp = tj.get("post_processor")
    if pp and pp.get("type") == "Sequence":  # pruned tokenizer: ByteLevel + TemplateProcessing
        pp["processors"] = [tmpl if p["type"] == "TemplateProcessing" else p for p in pp["processors"]]
    else:  # SmolLM2 tokenizer: a bare TemplateProcessing that adds nothing
        tj["post_processor"] = tmpl
    json.dump(tj, open(dst, "w"), ensure_ascii=False, indent=2)
    return start_id


def fix_tokenizer_config(src, dst, start_tok):
    tc = json.load(open(src))
    for k in ("backend", "is_local", "local_files_only"):
        tc.pop(k, None)
    extra = tc.pop("extra_special_tokens", None)  # a list here breaks transformers 4.x
    if isinstance(extra, list):
        tc["additional_special_tokens"] = extra
    elif isinstance(extra, dict) and extra:
        tc["extra_special_tokens"] = extra
    if tc.get("tokenizer_class") == "TokenizersBackend":  # transformers 5 only
        tc["tokenizer_class"] = "PreTrainedTokenizerFast"
    tc["bos_token"] = start_tok
    json.dump(tc, open(dst, "w"), ensure_ascii=False, indent=2)


def fix_config(src, dst, start_id):
    c = json.load(open(src))
    c["bos_token_id"] = start_id
    json.dump(c, open(dst, "w"), ensure_ascii=False, indent=2)


def link_or_copy(src, dst):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    for repo, (model_dir, start_tok, from_bilge) in RELEASES.items():
        src, out = ROOT / model_dir, ROOT / "hf" / repo
        if not (src / "model.safetensors").exists():
            print(f"skip {repo}: {model_dir}/model.safetensors not found")
            continue
        out.mkdir(parents=True, exist_ok=True)
        link_or_copy(src / "model.safetensors", out / "model.safetensors")
        start_id = fix_tokenizer_json(src / "tokenizer.json", out / "tokenizer.json", start_tok)
        fix_tokenizer_config(src / "tokenizer_config.json", out / "tokenizer_config.json", start_tok)
        for name in ("config.json", "generation_config.json"):
            fix_config(src / name, out / name, start_id)
        card = ROOT / "model_cards" / f"{repo}.md"
        if card.exists():
            shutil.copy2(card, out / "README.md")
        else:
            print(f"warning: no model card at {card}")
        if (src / "log.jsonl").exists():
            shutil.copy2(src / "log.jsonl", out / "training_log.jsonl")
        if from_bilge:
            write_bilge_license(out)
        print(f"{repo}: ready in hf/{repo} (inputs start with {start_tok}, id {start_id})")


if __name__ == "__main__":
    main()
