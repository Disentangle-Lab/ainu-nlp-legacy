---
language:
  - ain
  - en
  - ja
license: other
pretty_name: Ainu NLP Legacy Multi-Layer Corpus (ain / ainu1240)
size_categories:
  - 1K<n<10K
task_categories:
  - token-classification
  - text-generation
  - translation
tags:
  - ainu
  - polysynthetic
  - morphological-segmentation
  - tokenization
  - cldf
  - katakana-phonetic-extensions
  - endangered-languages
configs:
  - config_name: text
    default: true
    data_files:
      - split: all
        path: text/all.parquet
  - config_name: annotations
    data_files:
      - split: all
        path: annotations/all.parquet
---

# Ainu NLP Legacy (`ain` / `ainu1240`) — v0.2.0

## License-Separated Configs (Joined by `unit_id`)

To avoid copyleft contamination between Public Domain / CC-BY-4.0 text layers and CC-BY-SA-4.0 UD-derived annotations, the two layers are published as **separate Hugging Face Parquet configs** joined on `unit_id`:

1. **`text` (`text/all.parquet`, CC-BY-4.0 over Public Domain historical texts):** `unit_id`, `text_original`, `text_translit`, `text_norm`, translations, and document/dialect provenance.
2. **`annotations` (`annotations/all.parquet`, CC-BY-SA-4.0 for UD-derived rows / CC-BY-4.0 for Disentangle Lab rows):** `unit_id`, `morph_seg` (`=` and `-`), `gloss`, `gloss_status`, `boundary_gold_level`, and per-row `annotation_license`.

> *Legal note:* Users redistributing UD-derived annotations or digital transcriptions sourced from `KoichiYasuoka/UD-Ainu` should verify compliance with CC-BY-SA-4.0 derivative-works terms.

## Dialect Coverage & Stratified Document Splits (Zero Doc Overlap)

| Dialect | Units | Docs | Unique Word Types | Train / Test Docs | Cross-Split Word Overlap |
|---|---:|---:|---:|---:|---:|
| `chitose` | 10 | 2 | 10 | 1 / 1 | 0 (0.0%) |
| `horobetsu` | 862 | 5 | 686 | 3 / 2 | 56 (10.9%) |
| `sakhalin` | 41 | 3 | 33 | 2 / 1 | 0 (0.0%) |
| `saru` | 10023 | 47 | 2431 | 35 / 12 | 534 (57.0%) |

## Source Provenance & License Gate

| Source ID | Dialect | Original Text License | Digital/Annotation License | Status |
|---|---|---|---|---|
| `ninjal_ainu_folklore` | `multi` | NINJAL Institutional Copyright (all rights reserved; advance permission required) | Upstream NINJAL restricts redistribution (HF mirror wav2gloss/NINJAL-Ainu-Folklore lists CC-BY-SA-4.0, unverified upstream) | Blocked / Deferred |
| `pilsudski_1912_sakhalin` | `sakhalin` | Public Domain (published 1912; author died 1918) | CC-BY-4.0 (Disentangle Lab) | Published |
| `seed_verified_grammar` | `multi` | Public Domain / Factual lexical & grammatical examples | CC-BY-4.0 (Disentangle Lab) | Published |
| `ud_ainu_chiri1923` | `horobetsu` | Public Domain (Chiri Yukie 1923, author died 1922) | CC-BY-SA-4.0 (KoichiYasuoka/UD-Ainu LICENSE.txt) | Published |
| `ud_ainu_cyrillic1875` | `sakhalin` | Public Domain (published 1875; author died 1874) | CC-BY-SA-4.0 (KoichiYasuoka/UD-Ainu LICENSE.txt) | Published |
| `ud_ainu_kagake_edo` | `nemuro` | Public Domain (19th-century Edo manuscript; author died 1874) | CC-BY-SA-4.0 (KoichiYasuoka/UD-Ainu LICENSE.txt) | Blocked / Deferred |
| `ud_ainu_kanazawa1898` | `saru` | Public Domain (1898; US pre-1929; Japan expired 2017 prior to 2018 70-yr extension; NDL scan https://dl.ndl.go.jp/pid/993685/1/) | CC-BY-SA-4.0 (KoichiYasuoka/UD-Ainu LICENSE.txt; digital transcription & UD annotations) | Published |
| `ud_ainu_nam2020` | `saru` | IN COPYRIGHT (National Ainu Museum, 2020 — NOT Public Domain) | CC-BY-SA-4.0 (KoichiYasuoka/UD-Ainu) | Blocked / Deferred |

See [`DATASHEET.md`](./DATASHEET.md) for the complete Gebru et al. (2021) Datasheet for Datasets.
