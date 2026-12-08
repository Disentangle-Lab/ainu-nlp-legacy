"""Connector for NINJAL Glossed Audio Corpus of Ainu Folklore (Saru & Chitose dialects).

Reads local JSONL/TSV files placed under ``data/raw/ninjal_folklore/``.
IMPORTANT: ``ninjal_ainu_folklore`` defaults to ``redistribution_allowed: false``
in ``config/sources_catalog.json`` because upstream NINJAL asserts copyright.
Records loaded by this connector may be inspected locally, but ``LicenseGate``
automatically excludes them from public CLDF/Parquet exports unless upstream
redistribution permission is explicitly verified and recorded.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.database.schema import AinuUnit
from src.normalize.katakana import contains_katakana
from src.normalize.morphology import parse_morph_seg
from src.normalize.orthography import AinuOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw" / "ninjal_folklore"


class NinjalFolkloreConnector:
    """Connector for local NINJAL Ainu Folklore JSONL dumps (Saru & Chitose)."""

    source_id = "ninjal_ainu_folklore"

    def __init__(
        self,
        raw_dir: Path = DEFAULT_RAW_DIR,
        normalizer: AinuOrthographyNormalizer | None = None,
    ) -> None:
        self.raw_dir = raw_dir
        self.normalizer = normalizer or AinuOrthographyNormalizer()

    def load_units(self) -> list[AinuUnit]:
        if not self.raw_dir.exists():
            return []
        jsonl_files = sorted(self.raw_dir.glob("*.jsonl"))
        if not jsonl_files:
            return []

        units: list[AinuUnit] = []
        line_counters: dict[str, int] = {}
        uid = 0

        for fpath in jsonl_files:
            for raw_line in fpath.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                rec = json.loads(raw_line)
                orig = str(rec.get("text_original") or rec.get("transcription") or "").strip()
                if not orig:
                    continue
                dialect = str(rec.get("dialect", "saru")).strip().lower()
                if dialect not in ("saru", "chitose", "horobetsu", "sakhalin", "shizunai", "asahikawa", "kuril"):
                    dialect = "unknown"
                doc_id = str(rec.get("doc_id") or rec.get("story_id") or fpath.stem).strip()
                period = str(rec.get("period") or ("1977-1983" if dialect == "saru" else "1999-2000"))

                norm_res = self.normalizer.normalize(orig, orthography_system="ninjal_standard_latin")
                mseg_raw = str(rec.get("morph_seg") or norm_res.text_norm_with_boundaries).strip()
                parsed = parse_morph_seg(mseg_raw) if " " not in norm_res.text_norm else None

                line_counters[doc_id] = line_counters.get(doc_id, 0) + 1
                uid += 1
                script = "katakana_ext" if contains_katakana(orig) else "latin"

                units.append(
                    AinuUnit(
                        id=f"AIN-NINJAL-{dialect.upper()}-{uid:05d}",
                        source_id=self.source_id,
                        doc_id=doc_id,
                        line_num=line_counters[doc_id],
                        dialect=dialect,  # type: ignore[arg-type]
                        period=period,
                        script_original=script,  # type: ignore[arg-type]
                        text_original=norm_res.text_original,
                        text_translit=norm_res.text_translit,
                        text_norm=norm_res.text_norm,
                        morph_seg=parsed.morph_seg if parsed else mseg_raw,
                        gloss=str(rec.get("gloss", "")).strip(),
                        gloss_status="attested",
                        boundary_gold_level=parsed.gold_level if parsed else ("partial_gold_clitic" if "=" in mseg_raw else "unsegmented"),
                        translation_en=str(rec.get("translation_en", "")).strip(),
                        translation_ja=str(rec.get("translation_ja", "")).strip(),
                        unit_type="word" if " " not in norm_res.text_norm else "sentence",
                        confidence="high",
                        rules_version=norm_res.rules_version,
                    )
                )
        return units
