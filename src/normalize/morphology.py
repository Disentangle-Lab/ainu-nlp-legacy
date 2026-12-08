"""Ainu morphological boundary policy and parser.

Ainu is polysynthetic with:
  - '=' clitic / person-marker boundaries (e.g., a=kor, ku=oman, e=nukar, ci=koyki)
  - '-' affix / derivational / noun-incorporation boundaries (e.g., a=ke-p, cep-koyki, kor-pe)

Both '=' and '-' are preserved in `morph_seg` as typed gold / partial-gold boundaries,
while `text_norm` strips both markers to produce the clean surface form for tokenization probes.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Literal

BoundaryType = Literal["clitic", "affix"]
GoldLevel = Literal["full_gold", "partial_gold_clitic", "unsegmented"]


@dataclass(frozen=True)
class MorphSegmentation:
    """Parsed morphological segmentation of a single Ainu word."""

    morph_seg: str
    surface: str
    segments: tuple[str, ...]
    clitic_boundaries: frozenset[int]
    affix_boundaries: frozenset[int]
    all_boundaries: frozenset[int]
    boundary_types: dict[int, BoundaryType]
    n_morphemes: int
    gold_level: GoldLevel


def strip_boundary_markers(text: str) -> str:
    """Remove '=' and '-' boundary markers while preserving Unicode NFC."""
    return unicodedata.normalize("NFC", text).replace("=", "").replace("-", "")


def parse_morph_seg(morph_seg: str, explicit_gold_level: GoldLevel | None = None) -> MorphSegmentation:
    """Parse a single-word Ainu `morph_seg` string preserving typed '=' and '-' boundaries."""
    seg_nfc = unicodedata.normalize("NFC", morph_seg.strip())
    if not seg_nfc:
        return MorphSegmentation(
            morph_seg="",
            surface="",
            segments=(),
            clitic_boundaries=frozenset(),
            affix_boundaries=frozenset(),
            all_boundaries=frozenset(),
            boundary_types={},
            n_morphemes=0,
            gold_level=explicit_gold_level or "unsegmented",
        )

    segments: list[str] = []
    buf: list[str] = []
    clitic_b: set[int] = set()
    affix_b: set[int] = set()
    b_types: dict[int, BoundaryType] = {}
    char_pos = 0

    for ch in seg_nfc:
        if ch in ("=", "-"):
            if buf:
                segments.append("".join(buf))
                buf = []
            if char_pos > 0:
                if ch == "=":
                    clitic_b.add(char_pos)
                    b_types[char_pos] = "clitic"
                else:
                    affix_b.add(char_pos)
                    b_types[char_pos] = "affix"
        else:
            buf.append(ch)
            char_pos += 1

    if buf:
        segments.append("".join(buf))

    surface = "".join(segments)
    all_b = frozenset(clitic_b | affix_b)

    if explicit_gold_level is not None:
        glevel: GoldLevel = explicit_gold_level
    elif clitic_b and affix_b:
        glevel = "full_gold"
    elif clitic_b:
        glevel = "partial_gold_clitic"
    elif affix_b:
        glevel = "full_gold"
    else:
        glevel = "full_gold"  # monomorphemic verified word

    return MorphSegmentation(
        morph_seg=seg_nfc,
        surface=surface,
        segments=tuple(segments),
        clitic_boundaries=frozenset(clitic_b),
        affix_boundaries=frozenset(affix_b),
        all_boundaries=all_b,
        boundary_types=b_types,
        n_morphemes=len(segments),
        gold_level=glevel,
    )


def verify_surface_alignment(text_norm: str, morph_seg: str) -> bool:
    """Return True iff `morph_seg` without '=' and '-' equals `text_norm` (both NFC)."""
    norm_nfc = unicodedata.normalize("NFC", text_norm.strip())
    seg_surface = strip_boundary_markers(morph_seg.strip())
    return bool(norm_nfc) and (seg_surface == norm_nfc)
