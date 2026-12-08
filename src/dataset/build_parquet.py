"""Build license-separated Parquet + JSONL + Dataset Card bundle for Ainu NLP Legacy.

Implements Option A (Layer License Separation) by default so CC-BY-4.0 text layers
and CC-BY-SA-4.0 UD-derived annotation layers are NEVER mixed in the same Parquet row:
  - Config `text`        (CC-BY-4.0 over PD original texts + own translit/norm):
      unit_id, source_id, doc_id, line_num, dialect, period, script_original,
      text_original, text_translit, text_norm, translation_en, translation_ja,
      unit_type, confidence, rules_version, text_license
  - Config `annotations` (CC-BY-SA-4.0 for UD-derived rows; CC-BY-4.0 for own rows):
      unit_id, source_id, dialect, morph_seg, gloss, gloss_status,
      boundary_gold_level, annotation_license

Pass `--single-license-sa` to ALSO generate an optional unified CC-BY-SA-4.0 export
(`combined_cc_by_sa/all.parquet`) for users who prefer a single-table view.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.connectors.base import LicenseGate

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "ainu_units.csv"
SPLITS_JSON = REPO_ROOT / "data" / "processed" / "splits" / "doc_splits_by_dialect.json"
STATS_JSON = REPO_ROOT / "data" / "processed" / "corpus_stats.json"
DATASHEET_SRC = REPO_ROOT / "docs" / "DATASHEET.md"
CHANGELOG_SRC = REPO_ROOT / "CHANGELOG.md"
HF_DIR = REPO_ROOT / "data" / "processed" / "hf_repo"

TEXT_LAYER_COLUMNS = (
    "unit_id",
    "source_id",
    "doc_id",
    "line_num",
    "dialect",
    "period",
    "script_original",
    "text_original",
    "text_translit",
    "text_norm",
    "translation_en",
    "translation_ja",
    "unit_type",
    "confidence",
    "rules_version",
    "text_license",
)

ANNOTATION_LAYER_COLUMNS = (
    "unit_id",
    "source_id",
    "dialect",
    "morph_seg",
    "gloss",
    "gloss_status",
    "boundary_gold_level",
    "annotation_license",
)


def _to_text_row(r: dict[str, Any], gate: LicenseGate) -> dict[str, Any]:
    smeta = gate.get(r["source_id"])
    return {
        "unit_id": r["id"],
        "source_id": r["source_id"],
        "doc_id": r["doc_id"],
        "line_num": int(r["line_num"]),
        "dialect": r["dialect"],
        "period": r["period"],
        "script_original": r["script_original"],
        "text_original": r["text_original"],
        "text_translit": r["text_translit"],
        "text_norm": r["text_norm"],
        "translation_en": r["translation_en"],
        "translation_ja": r["translation_ja"],
        "unit_type": r["unit_type"],
        "confidence": r["confidence"],
        "rules_version": r["rules_version"],
        "text_license": smeta.text_license,
    }


def _to_annotation_row(r: dict[str, Any], gate: LicenseGate) -> dict[str, Any]:
    smeta = gate.get(r["source_id"])
    return {
        "unit_id": r["id"],
        "source_id": r["source_id"],
        "dialect": r["dialect"],
        "morph_seg": r["morph_seg"],
        "gloss": r["gloss"],
        "gloss_status": r["gloss_status"],
        "boundary_gold_level": r["boundary_gold_level"],
        "annotation_license": smeta.annotation_license,
    }


def _write_jsonl_and_parquet(records: list[dict[str, Any]], stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    with stem.with_suffix(".jsonl").open("w", encoding="utf-8") as fout:
        for r in records:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    if records:
        pq.write_table(pa.Table.from_pylist(records), stem.with_suffix(".parquet"))


def _render_dataset_card(stats: dict[str, Any], gate: LicenseGate) -> str:
    dialect_rows = []
    for d, info in sorted(stats["dialects"].items()):
        ov = info["cross_split_word_overlap"]
        dialect_rows.append(
            f"| `{d}` | {info['units']} | {info['documents']} | {info['unique_word_types']} "
            f"| {info['train_docs']} / {info['test_docs']} | {ov['exact_overlap_types']} ({ov['overlap_rate_of_test']*100:.1f}%) |"
        )
    dialect_md = "\n".join(dialect_rows)

    lic_rows = []
    for sid, meta in sorted(gate.sources.items()):
        status = "Published" if gate.is_redistributable(sid) else "Blocked / Deferred"
        lic_rows.append(
            f"| `{sid}` | `{meta.dialect}` | {meta.text_license} | {meta.annotation_license} | {status} |"
        )
    lic_md = "\n".join(lic_rows)

    return f"""---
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
{dialect_md}

## Source Provenance & License Gate

| Source ID | Dialect | Original Text License | Digital/Annotation License | Status |
|---|---|---|---|---|
{lic_md}

See [`DATASHEET.md`](./DATASHEET.md) for the complete Gebru et al. (2021) Datasheet for Datasets.
"""


def build_parquet_bundle(
    csv_path: Path = DB_CSV,
    splits_path: Path = SPLITS_JSON,
    stats_path: Path = STATS_JSON,
    out_dir: Path = HF_DIR,
    single_license_sa: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = LicenseGate()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))

    allowed_rows = [r for r in all_rows if gate.is_redistributable(r["source_id"])]
    text_rows = [_to_text_row(r, gate) for r in allowed_rows]
    annot_rows = [_to_annotation_row(r, gate) for r in allowed_rows]

    # Option A: Strictly separated configs (joined on unit_id)
    _write_jsonl_and_parquet(text_rows, out_dir / "text" / "all")
    _write_jsonl_and_parquet(annot_rows, out_dir / "annotations" / "all")

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    split_counts: dict[str, dict[str, int]] = {}
    for dialect, dinfo in splits["dialects"].items():
        tr = [r for r in dinfo["train_units"] if gate.is_redistributable(r["source_id"])]
        te = [r for r in dinfo["test_units"] if gate.is_redistributable(r["source_id"])]
        _write_jsonl_and_parquet([_to_text_row(r, gate) for r in tr], out_dir / "text" / "splits" / dialect / "train")
        _write_jsonl_and_parquet([_to_annotation_row(r, gate) for r in tr], out_dir / "annotations" / "splits" / dialect / "train")
        if te:
            _write_jsonl_and_parquet([_to_text_row(r, gate) for r in te], out_dir / "text" / "splits" / dialect / "test")
            _write_jsonl_and_parquet([_to_annotation_row(r, gate) for r in te], out_dir / "annotations" / "splits" / dialect / "test")
        split_counts[dialect] = {"train": len(tr), "test": len(te)}

    # Optional Option B: Single-license CC-BY-SA-4.0 combined export
    if single_license_sa:
        combined = [
            {**t, **{k: v for k, v in a.items() if k not in t}, "bundle_license": "CC-BY-SA-4.0"}
            for t, a in zip(text_rows, annot_rows, strict=True)
        ]
        _write_jsonl_and_parquet(combined, out_dir / "combined_cc_by_sa" / "all")

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    (out_dir / "README.md").write_text(_render_dataset_card(stats, gate), encoding="utf-8")

    if DATASHEET_SRC.exists():
        shutil.copy2(DATASHEET_SRC, out_dir / "DATASHEET.md")
    if CHANGELOG_SRC.exists():
        shutil.copy2(CHANGELOG_SRC, out_dir / "CHANGELOG.md")

    return {
        "hf_dir": str(out_dir),
        "published_units": len(allowed_rows),
        "text_config_rows": len(text_rows),
        "annotations_config_rows": len(annot_rows),
        "single_license_sa_exported": single_license_sa,
        "license_blocked_excluded": len(all_rows) - len(allowed_rows),
        "dialect_splits": split_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build license-separated Parquet configs for Ainu NLP Legacy.")
    parser.add_argument(
        "--single-license-sa",
        action="store_true",
        help="Also emit an optional unified CC-BY-SA-4.0 table under combined_cc_by_sa/all.parquet.",
    )
    args = parser.parse_args()
    print(json.dumps(build_parquet_bundle(single_license_sa=args.single_license_sa), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
