"""Versioned deterministic orthography normalizer for Ainu (ISO 639-3: ain).

Pipeline layers (strictly immutable — never overwrite `text_original`):
  1. `text_original`: diplomatic source text (Katakana Extended or Latin)
  2. `text_translit`: deterministic Latin transliteration (via katakana_to_latin if Katakana)
  3. `text_norm`: Unicode NFC normalized surface form (versioned rules, '=' and '-' stripped)
  4. `morph_seg`: normalized morpheme-segmented form preserving '=' (clitic) and '-' (affix)
  5. `gloss`: Leipzig interlinear gloss
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.normalize.katakana import contains_katakana, katakana_to_latin
from src.normalize.morphology import strip_boundary_markers

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES_PATH = REPO_ROOT / "config" / "orthography_rules.v1.json"


@dataclass(frozen=True)
class NormalizationResult:
    text_original: str
    text_translit: str
    text_norm: str
    text_norm_with_boundaries: str
    orthography_system: str
    rules_version: str
    applied_rule_ids: tuple[str, ...]


class AinuOrthographyNormalizer:
    """Multi-source versioned NFC orthography normalizer for Ainu."""

    def __init__(self, rules_path: Path = DEFAULT_RULES_PATH) -> None:
        self.rules_path = rules_path
        data: dict[str, Any] = json.loads(rules_path.read_text(encoding="utf-8"))
        self.version: str = data["version"]
        self._pre = [(r["id"], re.compile(r["pattern"]), r["replacement"]) for r in data["global_pre_rules"]]
        self._sources: dict[str, list[tuple[str, re.Pattern[str], str]]] = {
            src: [(r["id"], re.compile(r["pattern"]), r["replacement"]) for r in rules]
            for src, rules in data["source_rules"].items()
        }
        self._post = [(r["id"], re.compile(r["pattern"]), r["replacement"]) for r in data["global_post_rules"]]

    def normalize(
        self,
        text_original: str,
        orthography_system: str = "standard_latin_and_katakana_ext",
    ) -> NormalizationResult:
        """Compute immutable transliteration and normalized layers from `text_original`."""
        if orthography_system not in self._sources:
            raise ValueError(
                f"Unknown orthography_system '{orthography_system}'. "
                f"Expected one of {sorted(self._sources)}"
            )

        # Layer 1: original preserved strictly as NFC-checked diplomatic text (not lowercased/mutated)
        orig_preserved = text_original.strip()

        # Layer 2: deterministic transliteration (Katakana -> Latin if Katakana present, else NFC copy)
        if contains_katakana(orig_preserved):
            translit = katakana_to_latin(orig_preserved)
        else:
            translit = unicodedata.normalize("NFC", orig_preserved)

        # Layer 3: versioned deterministic normalization on top of translit
        text = unicodedata.normalize("NFC", translit).strip().lower()
        applied: list[str] = []

        for rule_id, pattern, repl in self._pre:
            new_text = pattern.sub(repl, text)
            if new_text != text:
                applied.append(rule_id)
                text = new_text

        for rule_id, pattern, repl in self._sources[orthography_system]:
            new_text = pattern.sub(repl, text)
            if new_text != text:
                applied.append(rule_id)
                text = new_text

        for rule_id, pattern, repl in self._post:
            new_text = pattern.sub(repl, text)
            if new_text != text:
                applied.append(rule_id)
                text = new_text

        text_with_boundaries = unicodedata.normalize("NFC", text.strip())
        text_norm = strip_boundary_markers(text_with_boundaries)

        return NormalizationResult(
            text_original=orig_preserved,
            text_translit=translit,
            text_norm=text_norm,
            text_norm_with_boundaries=text_with_boundaries,
            orthography_system=orthography_system,
            rules_version=self.version,
            applied_rule_ids=tuple(applied),
        )
