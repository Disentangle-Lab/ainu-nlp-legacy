# Ainu NLP Legacy (`ain` / `ainu1240`) — v0.1.0

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

Reproducible computational linguistics pipeline for **Ainu** (ISO 639-3: `ain`, Glottocode: `ainu1240`), reusing and extending Disentangle Lab's `cholon-nlp-legacy` architecture.

## Core Design Principles

1. **Five Immutable Linguistic Layers:** `text_original` → `text_translit` → `text_norm` → `morph_seg` → `gloss`. `text_original` is never overwritten.
2. **Deterministic Katakana Phonetic Extensions ↔ Latin (`src/normalize/katakana.py`):** Supports `U+31F0–U+31FF` (`ㇰ`, `ㇱ`, `ㇲ`, `ㇳ`, `ㇴ`, `ㇵ–ㇹ`, `ㇷ゚`, `ㇺ`, `ㇻ–ㇿ`), multi-codepoint handakuten graphemes (`ㇷ゚`, `ト゚`, `セ゚`), echo-vowel coda selection, and automated round-trip validation.
3. **Unicode NFC & Versioned Rules:** All normalization rules are versioned in [`config/orthography_rules.v1.json`](config/orthography_rules.v1.json).
4. **Polysynthetic Boundary Preservation (`src/normalize/morphology.py`):** Preserves both `=` (clitic person markers: `a=`, `ku=`, `e=`, `ci=`) and `-` (affixes / noun incorporation) as typed gold/partial-gold boundaries in `morph_seg`.
5. **Document-Level, Dialect-Isolated Splits:** Deduplicates within `(dialect, doc_id, unit_type, text_norm)` and splits strictly by `doc_id` per dialect (**Saru**, **Chitose**, **Horobetsu**, **Sakhalin**) — zero line-level leakage and zero cross-dialect mixing.
6. **License-Gated CLDF + Parquet Publication:** Separates original text license from digital/annotation license in [`config/sources_catalog.json`](config/sources_catalog.json) and [`docs/DATASHEET.md`](docs/DATASHEET.md). Unverified or restricted corpora cannot leak into public CLDF/Parquet exports.
7. **Tokenization Probe (`src/evaluation/tokenization_probe.py`):** Fertility, tokens/character, MBA (overall + separate `=` clitic and `-` affix recall), matched-k random baseline, Spearman $\rho$, and 95% bootstrap CIs.

## Quickstart

```bash
python -m src.database.build_db
python -m src.evaluation.splits_and_stats
python -m src.dataset.build_cldf
python -m src.dataset.build_parquet
python -m src.evaluation.tokenization_probe
pytest
```

## License

- **Code, pipeline, normalizer, and Disentangle Lab annotations:** **Apache License 2.0** ([`LICENSE`](LICENSE)).
- **Primary corpus texts & external annotations:** Tracked per-source in [`config/sources_catalog.json`](config/sources_catalog.json) and [`docs/DATASHEET.md`](docs/DATASHEET.md).
