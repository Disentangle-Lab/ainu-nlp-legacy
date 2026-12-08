# Changelog — Ainu NLP Legacy (`ain` / `ainu1240`)

## v0.1.0 — 2026-12-08

### Added
- **Five immutable linguistic layers** (`text_original` → `text_translit` → `text_norm` → `morph_seg` → `gloss`) with Unicode NFC enforcement and versioned normalization rules (`config/orthography_rules.v1.json`).
- **Deterministic Katakana Phonetic Extensions ↔ Latin transliterator** (`src/normalize/katakana.py`) covering `U+31F0–U+31FF` (`ㇰ`, `ㇱ`, `ㇲ`, `ㇳ`, `ㇴ`, `ㇵ–ㇹ`, `ㇷ゚`, `ㇺ`, `ㇻ–ㇿ`), multi-codepoint handakuten graphemes (`ㇷ゚`, `ト゚`, `セ゚`), Sakhalin long vowels (`ー`), and exact round-trip validation.
- **Typed polysynthetic boundary policy** (`src/normalize/morphology.py`) preserving `=` (clitic person markers: `a=`, `ku=`, `e=`, `ci=`, `=as`) and `-` (affixes / noun incorporation) separately in `morph_seg`.
- **License-gated connectors & per-layer license separation (Option A):**
  - Published Parquet configs separated into `text` (**CC-BY-4.0** over Public Domain historical texts) and `annotations` (**CC-BY-SA-4.0** for `UD-Ainu`-derived rows / **CC-BY-4.0** for Disentangle Lab rows), joined on `unit_id`, plus optional `--single-license-sa` export.
  - Verified and ingested: `ud_ainu_chiri1923` (Horobetsu 1923, *Ainu Shin'yōshū*), `ud_ainu_kanazawa1898` (Saru/Hokkaido 1898, *Ainu Kaiwa Jiten*, NDL scan `pid/993685`), `ud_ainu_cyrillic1875` (Sakhalin 1875, Dobrotvorsky), and `seed_verified_grammar`.
  - Blocked in `LicenseGate`: `ud_ainu_nam2020` (2020 National Ainu Museum guidebook under copyright) and `ninjal_ainu_folklore` (upstream NINJAL copyright; written permission pending). Deferred `ud_ainu_kagake_edo` (unspaced Edo katakana) to v0.2.0.
- **Document-grouped, source- and dialect-stratified splits** (`src/evaluation/splits_and_stats.py`) with explicit cross-split exact `text_norm` overlap audit.
- **Stratified 5-tokenizer probe with document cluster-bootstrap** (`src/evaluation/stratified_probe.py`) reporting Chiri (1923 verse) vs. Kanazawa (1898 dictionary) separately, split into monomorphemic vs. polymorphemic word types, plus document-held-out BPE sweeps (`V ∈ {64, 128, 256, 512}`) both with and without train/test lexical overlap filtering.

### Fixed
- **`google/mt5-base` standalone `'▁'` offset bug:** Manual 5-word spot-checks revealed that fast SentencePiece tokenizers for `google/mt5-base` emit standalone leading `'▁'` with offset `(0, 1)` rather than `(0, 0)` (e.g., `ciki → ['▁', 'ciki']`, `offsets=[(0, 1), (0, 4)]`), which previously injected a spurious internal boundary at character index `1`. Fixed in `_hf_char_boundaries` by explicitly skipping `piece == "▁" or start == end`.
- **In-domain BPE leakage & circular rule baseline:** Moved BPE training strictly to `train_doc_ids` evaluated on held-out `test_doc_ids` (zero document overlap) and isolated `ainu_rule_clitic_oracle` as a circular reference upper bound on `=`.
