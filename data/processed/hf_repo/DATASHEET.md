# Datasheet for Datasets — Ainu NLP Legacy (`ain` / `ainu1240`)

*Following Gebru et al. (2021), "Datasheets for Datasets", Communications of the ACM 64(12).*

---

## 1. Motivation

- **Purpose:** Provide a reproducible, multi-layer computational linguistics corpus, deterministic Katakana Phonetic Extensions ↔ Latin transliterator, versioned NFC orthography normalizer, dialect-isolated document-level splits, CLDF + Parquet publication bundle, and morphological tokenization probe for **Ainu** (`ISO 639-3: ain`, `Glottocode: ainu1240`).
- **Creator:** Maria Contreras / Disentangle Lab (2026).
- **Design lineage:** Reuses the Disentangle Lab pipeline architecture established for Cholón / Seeptsá (`cholon-nlp-legacy`), extended for polysynthetic clitic (`=`) vs. affix/incorporation (`-`) morphology, dual-script Katakana Phonetic Extensions (`U+31F0–U+31FF`), dialect isolation, and strict per-source license gating.

---

## 2. Composition & Five Immutable Linguistic Layers

Every record preserves five separate layers; `text_original` is **never overwritten**:

1. `text_original`: Diplomatic transcription from the primary source (Katakana Extended or Latin).
2. `text_translit`: Deterministic Latin transliteration in Unicode NFC (`src/normalize/katakana.py`).
3. `text_norm`: Versioned normalized surface form in Unicode NFC (`config/orthography_rules.v1.json`, `v1.0.0`), with `=` and `-` stripped.
4. `morph_seg`: Morpheme-segmented form explicitly preserving `=` (clitic person markers: `a=`, `ku=`, `e=`, `ci=`, `en=`, `un=`) and `-` (affixes and noun incorporation) as typed gold / partial-gold boundaries.
5. `gloss`: Leipzig-style interlinear gloss (`gloss_status`: `attested` | `analysis` | `unverified`).

### Dialect Separation & Source-Skew Disclosure
Dialects (**Saru**, **Chitose**, **Horobetsu**, **Sakhalin**, etc.) are tagged per source/document and are **never mixed** inside the same train/test split. All train/test splits are grouped strictly by `doc_id` (never by line) to prevent document-level data leakage.

> **Source, genre & dialect skew warning:** In v0.1.0, **Kanazawa (1898, Saru/Hokkaido conversation dictionary)** accounts for `10,002/10,936` units (`91.5%`) and is predominantly monomorphemic (**`13.0%` polymorphemic**: `315/2,419` unique word types; evaluation unit = **word types**, not tokens). **Chiri (1923, Horobetsu *kamuy yukar* verse)** comprises `854` units (`680` unique word types, **`52.1%` polymorphemic**, `1.644` morphemes/type across `3` poems — reported descriptively with word-level bootstrap only). Because genre and morphological density differ sharply across sources, metrics are reported **per source** without an amalgamated pan-Ainu score.

### Morphological Segmentation Provenance (Partial Gold Disclosure)
The corpus distinguishes `=` (clitic person markers: `a=`, `ku=`, `e=`, `ci=`, `=as`, etc.) from `-` (affixes, compounds, and noun incorporation). **Annotator provenance is explicitly disclosed per source:**
- **`ud_ainu_chiri1923`, `ud_ainu_kanazawa1898`, `ud_ainu_cyrillic1875`:** Both `=` and `-` boundaries are derived deterministically from **Koichi Yasuoka's `UD-Ainu` CoNLL-U annotations** (`SpaceAfter=No` joins inside orthographic words, where `=` is assigned iff an adjacent token's UD `LEMMA` carries a clitic marker such as `ci=` or `=as`, and `-` is assigned to all other `SpaceAfter=No` subword joins). These boundaries come from **UD-Ainu**, **not** from an independent second human annotator.
- **`seed_verified_grammar`:** Boundaries (`=` and `-`) represent single-annotator grammar-grounded operationalization (Disentangle Lab); independent second-annotator IAA is pending.
- **Circularity note:** Any rule-based clitic segmenter (`ainu_rule_clitic_oracle`) that matches Ainu person clitics is partially **circular** on `=` boundaries and is reported strictly as a reference upper bound, never as a comparable zero-shot or statistical tokenizer.

---

## 3. Source Provenance & License Audit (Per-Layer Separation)

A strict separation is enforced between **original historical text copyright**, **own transliteration/normalization layers (CC-BY-4.0)**, and **UD-derived annotation layers (CC-BY-SA-4.0)**. Public Parquet exports **never mix CC-BY-4.0 and CC-BY-SA-4.0 in the same row**: they are published as two Hugging Face configs (`text` and `annotations`) joined on `unit_id` (with an optional `--single-license-sa` export if requested).

### Per-Layer License Table

| Layer / Parquet Config | Columns | License | Notes |
|---|---|---|---|
| **Code & pipeline** | `src/`, `config/`, `tests/` | **Apache-2.0** | Disentangle Lab standard code license |
| **`text` config** | `unit_id`, `text_original`, `text_translit`, `text_norm`, translations, provenance | **CC-BY-4.0** (over Public Domain texts) | Consumers using only text do not inherit ShareAlike *(verify UD-Ainu CC-BY-SA-4.0 terms regarding modern digital transcriptions)* |
| **`annotations` config** | `unit_id`, `morph_seg`, `gloss`, `gloss_status`, `boundary_gold_level` | **CC-BY-SA-4.0** (UD-Ainu rows) / **CC-BY-4.0** (own seed rows) | Tagged per row in `annotation_license` |

### Per-Source Provenance & `LicenseGate` Status

| Source ID | Dialect(s) | Period | Original Text License & Scan Provenance | Digital Transcription / Annotation License | Redistribution Gate |
|---|---|---|---|---|---|
| `seed_verified_grammar` | Saru, Chitose, Horobetsu, Sakhalin | 1912–2026 | Public Domain / Factual lexical & grammatical examples | **CC-BY-4.0** (Disentangle Lab) | **Allowed** (verified 2026-12-08) |
| `ud_ainu_chiri1923` | Horobetsu | 1923 | Public Domain (Chiri Yukie, *Ainu Shin'yōshū* 1923; author d. 1922) | **CC-BY-SA-4.0** (`KoichiYasuoka/UD-Ainu` `LICENSE.txt`) | **Allowed** (`annotations` in SA) |
| `ud_ainu_kanazawa1898` | Saru (Hokkaido) | 1898 | Public Domain (Jimbo & Kanazawa 1898, *Ainu Kaiwa Jiten*; US pre-1929; JP expired 2017; NDL scan `https://dl.ndl.go.jp/pid/993685/1/`) | **CC-BY-SA-4.0** (`KoichiYasuoka/UD-Ainu` `LICENSE.txt`) | **Allowed** (`annotations` in SA) |
| `ud_ainu_cyrillic1875` | Sakhalin | 1875 | Public Domain (Dobrotvorsky 1875, *Ainsko-russkii slovar'*; author d. 1874) | **CC-BY-SA-4.0** (`KoichiYasuoka/UD-Ainu` `LICENSE.txt`) | **Allowed** (`annotations` in SA) |
| `ud_ainu_kagake_edo` | Nemuro | 1800s | Public Domain (Kaga Denzo, d. 1874, *Gorin Meigikai*) | **CC-BY-SA-4.0** (`KoichiYasuoka/UD-Ainu`) | **Deferred to v0.2.0** (unspaced Edo katakana) |
| `ud_ainu_nam2020` | Saru | 2020 | **IN COPYRIGHT** (National Ainu Museum Guidebook, 2020) | CC-BY-SA-4.0 (`KoichiYasuoka/UD-Ainu`) | **PERMANENTLY BLOCKED** |
| `ninjal_ainu_folklore` | Saru, Chitose | 1977–2000 | NINJAL institutional copyright (advance permission required) | Upstream NINJAL restricts redistribution (HF mirror unverified upstream) | **Blocked (permission request pending)** |
| `pilsudski_1912_sakhalin` | Sakhalin | 1902–1912 | Public Domain (Piłsudski 1912, d. 1918) | **CC-BY-4.0** (Disentangle Lab) | **Allowed** (verified 2026-12-08) |

> *Legal disclaimer:* The authors are linguists/researchers, not lawyers. Downstream users should independently review `KoichiYasuoka/UD-Ainu`'s CC-BY-SA-4.0 license terms regarding derivative works and digital transcriptions of historical texts.

---

## 4. Preprocessing, Normalization & Transliteration

- **Unicode:** All normalized layers enforce **Unicode NFC**. Multi-codepoint Katakana Phonetic Extension graphemes such as `ㇷ゚` (`U+31F7 + U+309A`), `ト゚` (`U+30C8 + U+309A`), and `セ゚` (`U+30BB + U+309A`) are matched before single-codepoint extensions (`ㇷ`, `ㇰ`, `ㇱ`, `ㇳ`, `ㇻ–ㇿ`, etc.).
- **Versioned rules:** Every orthography rule has a stable ID in `config/orthography_rules.v1.json` (`v1.0.0`).
- **Deduplication:** Deduplicated strictly within `(dialect, doc_id, unit_type, text_norm)` with counts logged in `data/database/dedup_report.json`.

---

## 5. Distribution & Maintenance

- **Code license:** **Apache License 2.0** (`LICENSE`).
- **Formats:** CLDF (`data/processed/cldf/`), Parquet + JSONL (`data/processed/hf_repo/`), SQLite + CSV (`data/database/`).
- **DOI:** Configured via `.zenodo.json` and `CITATION.cff` for archival release.
- **Ethical considerations:** Ainu is a critically endangered Indigenous language of Hokkaido, Sakhalin, and the Kuril Islands. All modern oral-literature recordings remain subject to community and institutional rights; no restricted corpus is redistributed without explicit upstream licensing.
