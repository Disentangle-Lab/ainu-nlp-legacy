"""Pydantic v2 schema for the Ainu multi-layer linguistic database.

Enforces 5 separate, immutable linguistic layers (never overwriting `text_original`):
  1. `text_original`  — diplomatic transcription from primary source (Katakana Extended or Latin)
  2. `text_translit`  — deterministic Latin transliteration (NFC)
  3. `text_norm`      — versioned normalized surface form (NFC, '=' and '-' stripped)
  4. `morph_seg`      — morpheme-segmented form preserving '=' (clitic) and '-' (affix) boundaries
  5. `gloss`          — Leipzig-style interlinear gloss
"""

from __future__ import annotations

import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DialectId = Literal["saru", "chitose", "horobetsu", "sakhalin", "nemuro", "shizunai", "asahikawa", "kuril", "unknown"]
ScriptType = Literal["latin", "katakana_ext", "katakana_edo", "cyrillic", "mixed"]
UnitType = Literal["word", "phrase", "sentence", "paradigm"]
GlossStatus = Literal["attested", "analysis", "unverified"]
BoundaryGoldLevel = Literal["full_gold", "partial_gold_clitic", "unsegmented"]
ConfidenceLevel = Literal["high", "medium", "low"]


class AinuUnit(BaseModel):
    """A single traceable multi-layer Ainu linguistic unit."""

    id: str = Field(..., min_length=1, description="Unique stable unit ID, e.g., AIN-SEED-SARU-0001")
    source_id: str = Field(..., min_length=1, description="Source ID from config/sources_catalog.json")
    doc_id: str = Field(..., min_length=1, description="Document/story/poem ID for leak-free document-level splits")
    line_num: int = Field(..., ge=1, description="1-based line or utterance index inside doc_id")
    dialect: DialectId = Field(..., description="Ainu dialect tag (never mixed across splits)")
    period: str = Field(..., min_length=1, description="Attestation year or period, e.g., '1923', '1977-1983'")
    script_original: ScriptType = Field(..., description="Script of text_original: latin | katakana_ext | mixed")

    # 5 immutable linguistic layers
    text_original: str = Field(..., min_length=1, description="Layer 1: Untouched diplomatic text from source")
    text_translit: str = Field(..., min_length=1, description="Layer 2: Deterministic Latin transliteration (NFC)")
    text_norm: str = Field(..., min_length=1, description="Layer 3: Versioned normalized surface form (NFC)")
    morph_seg: str = Field(default="", description="Layer 4: Morpheme segmentation preserving '=' and '-'")
    gloss: str = Field(default="", description="Layer 5: Leipzig interlinear gloss")

    gloss_status: GlossStatus = Field(default="attested")
    boundary_gold_level: BoundaryGoldLevel = Field(default="unsegmented")
    translation_en: str = Field(default="", description="English translation")
    translation_ja: str = Field(default="", description="Japanese translation")
    unit_type: UnitType = Field(default="word")
    confidence: ConfidenceLevel = Field(default="high")
    rules_version: str = Field(default="1.0.0", description="orthography_rules version applied to text_norm")

    @field_validator("text_original", "text_translit", "text_norm", "source_id", "doc_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field must be non-empty")
        return s

    @field_validator("text_translit", "text_norm", "morph_seg")
    @classmethod
    def _enforce_nfc(cls, v: str) -> str:
        return unicodedata.normalize("NFC", v.strip())


CSV_COLUMNS: list[str] = [
    "id",
    "source_id",
    "doc_id",
    "line_num",
    "dialect",
    "period",
    "script_original",
    "text_original",
    "text_translit",
    "text_norm",
    "morph_seg",
    "gloss",
    "gloss_status",
    "boundary_gold_level",
    "translation_en",
    "translation_ja",
    "unit_type",
    "confidence",
    "rules_version",
]
