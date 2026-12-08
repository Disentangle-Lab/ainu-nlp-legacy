"""Deterministic Ainu Katakana (incl. Katakana Phonetic Extensions U+31F0-U+31FF) <-> Latin transliterator.

Supports:
  - Unicode NFC normalization on all inputs and outputs.
  - Full Katakana Phonetic Extensions block (ㇰ, ㇱ, ㇲ, ㇳ, ㇴ, ㇵ, ㇶ, ㇷ, ㇷ゚, ㇸ, ㇹ, ㇺ, ㇻ, ㇼ, ㇽ, ㇾ, ㇿ).
  - Multi-codepoint graphemes such as ㇷ゚ (U+31F7 + U+309A), ト゚ (U+30C8 + U+309A), セ゚ (U+30BB + U+309A).
  - Ainu extended syllables (トゥ, ティ, チェ, ツァ/ツィ/ツェ/ツォ, ウィ/ウェ/ウォ, イェ).
  - Echo-vowel selection for syllable-final -r (ㇻ/ㇼ/ㇽ/ㇾ/ㇿ) and -h (ㇵ/ㇶ/ㇷ/ㇸ/ㇹ) in Latin -> Katakana.
  - Preservation of morphological boundary markers ('=' clitic, '-' affix/incorporation) and whitespace.
  - Round-trip validation in both directions (kat->lat->kat and lat->kat->lat).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Katakana -> Latin longest-match table (NFC-normalized keys)
# ---------------------------------------------------------------------------
KATAKANA_TO_LATIN_MAP: dict[str, str] = {
    # Multi-codepoint Ainu special kana (combining handakuten U+309A)
    "\u31f7\u309a": "p",  # ㇷ゚ final -p
    "\u30c8\u309a": "tu",  # ト゚ tu
    "\u30c4\u309a": "tu",  # ツ゚ tu (variant)
    "\u30bb\u309a": "ce",  # セ゚ ce
    # Extended digraphs (2-char katakana)
    "トゥ": "tu",
    "ティ": "ti",
    "チャ": "ca",
    "チュ": "cu",
    "チェ": "ce",
    "チョ": "co",
    "ツァ": "ca",
    "ツィ": "ci",
    "ツェ": "ce",
    "ツォ": "co",
    "ウィ": "wi",
    "ウェ": "we",
    "ウォ": "wo",
    "イェ": "ye",
    "シャ": "sa",
    "シュ": "su",
    "シェ": "se",
    "ショ": "so",
    # Katakana Phonetic Extensions (U+31F0-U+31FF) — final consonants
    "\u31f0": "k",  # ㇰ
    "\u31f1": "s",  # ㇱ
    "\u31f2": "s",  # ㇲ
    "\u31f3": "t",  # ㇳ
    "\u31f4": "n",  # ㇴ
    "\u31f5": "h",  # ㇵ (after a)
    "\u31f6": "h",  # ㇶ (after i)
    "\u31f7": "h",  # ㇷ (after u)
    "\u31f8": "h",  # ㇸ (after e)
    "\u31f9": "h",  # ㇹ (after o)
    "\u31fa": "m",  # ㇺ
    "\u31fb": "r",  # ㇻ (after a)
    "\u31fc": "r",  # ㇼ (after i)
    "\u31fd": "r",  # ㇽ (after u)
    "\u31fe": "r",  # ㇾ (after e)
    "\u31ff": "r",  # ㇿ (after o)
    # Small glide codas used in Ainu Katakana
    "ィ": "y",
    "ゥ": "w",
    # Standard CV katakana
    "ア": "a",
    "イ": "i",
    "ウ": "u",
    "エ": "e",
    "オ": "o",
    "カ": "ka",
    "キ": "ki",
    "ク": "ku",
    "ケ": "ke",
    "コ": "ko",
    "サ": "sa",
    "シ": "si",
    "ス": "su",
    "セ": "se",
    "ソ": "so",
    "タ": "ta",
    "チ": "ci",
    "ツ": "cu",
    "テ": "te",
    "ト": "to",
    "ナ": "na",
    "ニ": "ni",
    "ヌ": "nu",
    "ネ": "ne",
    "ノ": "no",
    "ハ": "ha",
    "ヒ": "hi",
    "フ": "hu",
    "ヘ": "he",
    "ホ": "ho",
    "パ": "pa",
    "ピ": "pi",
    "プ": "pu",
    "ペ": "pe",
    "ポ": "po",
    "マ": "ma",
    "ミ": "mi",
    "ム": "mu",
    "メ": "me",
    "モ": "mo",
    "ヤ": "ya",
    "ユ": "yu",
    "ヨ": "yo",
    "ラ": "ra",
    "リ": "ri",
    "ル": "ru",
    "レ": "re",
    "ロ": "ro",
    "ワ": "wa",
    "ン": "n",
}

# Pre-sorted keys longest-first for greedy deterministic matching
_KAT_KEYS_BY_LEN: list[str] = sorted(KATAKANA_TO_LATIN_MAP.keys(), key=len, reverse=True)

# ---------------------------------------------------------------------------
# Latin -> Katakana canonical tables
# ---------------------------------------------------------------------------
_CV_LATIN_TO_KAT: dict[str, str] = {
    "ka": "カ", "ki": "キ", "ku": "ク", "ke": "ケ", "ko": "コ",
    "sa": "サ", "si": "シ", "su": "ス", "se": "セ", "so": "ソ",
    "ta": "タ", "ti": "ティ", "tu": "トゥ", "te": "テ", "to": "ト",
    "ca": "チャ", "ci": "チ", "cu": "チュ", "ce": "チェ", "co": "チョ",
    "na": "ナ", "ni": "ニ", "nu": "ヌ", "ne": "ネ", "no": "ノ",
    "ha": "ハ", "hi": "ヒ", "hu": "フ", "he": "ヘ", "ho": "ホ",
    "pa": "パ", "pi": "ピ", "pu": "プ", "pe": "ペ", "po": "ポ",
    "ma": "マ", "mi": "ミ", "mu": "ム", "me": "メ", "mo": "モ",
    "ya": "ヤ", "ye": "イェ", "yu": "ユ", "yo": "ヨ",
    "ra": "ラ", "ri": "リ", "ru": "ル", "re": "レ", "ro": "ロ",
    "wa": "ワ", "wi": "ウィ", "we": "ウェ", "wo": "ウォ",
}

_VOWEL_LATIN_TO_KAT: dict[str, str] = {
    "a": "ア", "i": "イ", "u": "ウ", "e": "エ", "o": "オ",
}

# Echo-vowel coda maps for -r and -h
_CODA_R_BY_VOWEL: dict[str, str] = {
    "a": "\u31fb",  # ㇻ
    "i": "\u31fc",  # ㇼ
    "u": "\u31fd",  # ㇽ
    "e": "\u31fe",  # ㇾ
    "o": "\u31ff",  # ㇿ
}

_CODA_H_BY_VOWEL: dict[str, str] = {
    "a": "\u31f5",  # ㇵ
    "i": "\u31f6",  # ㇶ
    "u": "\u31f7",  # ㇷ
    "e": "\u31f8",  # ㇸ
    "o": "\u31f9",  # ㇹ
}

_SIMPLE_CODA_LATIN_TO_KAT: dict[str, str] = {
    "k": "\u31f0",         # ㇰ
    "s": "\u31f1",         # ㇱ
    "t": "\u31f3",         # ㇳ
    "n": "ン",             # ン (standard coda nasal)
    "p": "\u31f7\u309a",   # ㇷ゚
    "m": "\u31fa",         # ㇺ
    "y": "ィ",             # ィ (small i for unambiguous coda -y round-trip)
    "w": "ゥ",             # ゥ (small u for unambiguous coda -w round-trip)
}

_VOWELS = set("aeiou")
_KATAKANA_RE = re.compile(r"[\u30A0-\u30FF\u31F0-\u31FF]")


def contains_katakana(text: str) -> bool:
    """Return True if text contains any Katakana or Katakana Phonetic Extension character."""
    return bool(_KATAKANA_RE.search(text))


def katakana_to_latin(text: str) -> str:
    """Deterministically transliterate Ainu Katakana (with U+31F0-U+31FF extensions) to academic Latin.

    Preserves '=', '-', spaces, and punctuation. Always normalizes input/output to Unicode NFC.
    """
    nfc = unicodedata.normalize("NFC", text)
    out: list[str] = []
    i = 0
    n = len(nfc)

    while i < n:
        ch = nfc[i]

        # Long vowel mark ー (Sakhalin Ainu): repeat previous Latin vowel
        if ch == "ー":
            if out and out[-1] and out[-1][-1] in _VOWELS:
                out.append(out[-1][-1])
            else:
                out.append("ー")
            i += 1
            continue

        # Small tsu ッ: geminate next consonant if followed by CV, else coda 't'
        if ch == "ッ":
            if i + 1 < n:
                nxt_matched = None
                for key in _KAT_KEYS_BY_LEN:
                    if nfc.startswith(key, i + 1):
                        nxt_matched = KATAKANA_TO_LATIN_MAP[key]
                        break
                if nxt_matched and nxt_matched[0] not in _VOWELS:
                    out.append(nxt_matched[0])
                    i += 1
                    continue
            out.append("t")
            i += 1
            continue

        # Longest-match lookup
        matched = False
        for key in _KAT_KEYS_BY_LEN:
            if nfc.startswith(key, i):
                out.append(KATAKANA_TO_LATIN_MAP[key])
                i += len(key)
                matched = True
                break

        if not matched:
            out.append(ch)
            i += 1

    return unicodedata.normalize("NFC", "".join(out))


def _latin_token_to_katakana(token: str, use_long_vowel_mark: bool = False) -> str:
    """Convert a single lowercase academic Latin Ainu token (no spaces) to canonical Katakana Extended."""
    out: list[str] = []
    i = 0
    n = len(token)
    last_vowel = "u"  # fallback echo vowel if word-initial coda ever occurs

    while i < n:
        ch = token[i]

        # Preserve morphological boundary markers & punctuation directly
        if ch in ("=", "-", "'", ".", ",", "?", "!", ";", ":"):
            out.append(ch)
            i += 1
            continue

        # Optional Sakhalin long-vowel mark for doubled identical vowels (aa -> アー)
        if use_long_vowel_mark and ch in _VOWELS and i + 1 < n and token[i + 1] == ch:
            out.append(_VOWEL_LATIN_TO_KAT[ch] + "ー")
            last_vowel = ch
            i += 2
            continue

        # Try CV digraph first (e.g. ka, ci, tu, ye, wi)
        if i + 1 < n and token[i : i + 2] in _CV_LATIN_TO_KAT:
            cv = token[i : i + 2]
            out.append(_CV_LATIN_TO_KAT[cv])
            last_vowel = cv[1]
            i += 2
            continue

        # Standalone vowel
        if ch in _VOWEL_LATIN_TO_KAT:
            out.append(_VOWEL_LATIN_TO_KAT[ch])
            last_vowel = ch
            i += 1
            continue

        # Coda -r (echo-vowel harmonic small katakana ㇻ/ㇼ/ㇽ/ㇾ/ㇿ)
        if ch == "r":
            out.append(_CODA_R_BY_VOWEL.get(last_vowel, "\u31fd"))
            i += 1
            continue

        # Coda -h (echo-vowel harmonic small katakana ㇵ/ㇶ/ㇷ/ㇸ/ㇹ)
        if ch == "h":
            out.append(_CODA_H_BY_VOWEL.get(last_vowel, "\u31f7"))
            i += 1
            continue

        # Other simple codas (k, s, t, n, p, m, y, w)
        if ch in _SIMPLE_CODA_LATIN_TO_KAT:
            out.append(_SIMPLE_CODA_LATIN_TO_KAT[ch])
            i += 1
            continue

        # Pass through unknown characters unchanged
        out.append(ch)
        i += 1

    return unicodedata.normalize("NFC", "".join(out))


def latin_to_katakana(text: str, use_long_vowel_mark: bool = False) -> str:
    """Deterministically transliterate academic Latin Ainu to canonical Katakana Extended (NFC)."""
    nfc = unicodedata.normalize("NFC", text).lower()
    # Normalize practical ch/sh -> c/s before conversion
    nfc = nfc.replace("ch", "c").replace("sh", "s")
    parts = re.split(r"(\s+)", nfc)
    converted = [
        p if p.isspace() else _latin_token_to_katakana(p, use_long_vowel_mark=use_long_vowel_mark)
        for p in parts
    ]
    return unicodedata.normalize("NFC", "".join(converted))


@dataclass(frozen=True)
class RoundTripReport:
    direction: str
    source_text: str
    intermediate_text: str
    roundtrip_text: str
    is_exact_match: bool


def validate_roundtrip(
    text: str,
    direction: str = "lat2kat2lat",
    use_long_vowel_mark: bool = False,
) -> RoundTripReport:
    """Validate deterministic round-trip transliteration in either direction."""
    nfc = unicodedata.normalize("NFC", text)
    if direction == "lat2kat2lat":
        canonical_src = nfc.lower().replace("ch", "c").replace("sh", "s")
        mid = latin_to_katakana(canonical_src, use_long_vowel_mark=use_long_vowel_mark)
        back = katakana_to_latin(mid)
        return RoundTripReport(
            direction=direction,
            source_text=canonical_src,
            intermediate_text=mid,
            roundtrip_text=back,
            is_exact_match=(back == canonical_src),
        )
    if direction == "kat2lat2kat":
        mid = katakana_to_latin(nfc)
        back = latin_to_katakana(mid, use_long_vowel_mark=use_long_vowel_mark)
        return RoundTripReport(
            direction=direction,
            source_text=nfc,
            intermediate_text=mid,
            roundtrip_text=back,
            is_exact_match=(back == nfc),
        )
    raise ValueError(f"Unsupported direction '{direction}'. Use 'lat2kat2lat' or 'kat2lat2kat'.")
