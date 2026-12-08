"""Parameterized CoNLL-U connector for verified Universal Dependencies Ainu sources.

Supports:
  - `ud_ainu_chiri1923`    (`ain_syos-ud-test.conllu`, Horobetsu, 1923, Latin)
  - `ud_ainu_kanazawa1898` (`ain_kanazawa-ud-train.conllu`, Saru/Hokkaido, 1898, Latin)
  - `ud_ainu_cyrillic1875` (`ain_cyrillic-ud-test.conllu`, Sakhalin, 1875, Cyrillic)

Explicitly excludes `ain_nam-ud-test.conllu` (2020 copyright, blocked) and
`ain_kagake-ud-test.conllu` (Edo unspaced katakana, deferred to v0.2.0).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from src.database.schema import AinuUnit, DialectId, ScriptType
from src.normalize.morphology import parse_morph_seg, verify_surface_alignment
from src.normalize.orthography import AinuOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw" / "ud_ainu"


@dataclass(frozen=True)
class UDSourceSpec:
    source_id: str
    filename: str
    id_prefix: str
    dialect: DialectId
    period: str
    script_original: ScriptType
    orthography_system: str


UD_SOURCE_SPECS: dict[str, UDSourceSpec] = {
    "ud_ainu_chiri1923": UDSourceSpec(
        source_id="ud_ainu_chiri1923",
        filename="ain_syos-ud-test.conllu",
        id_prefix="AIN-SYOS1923",
        dialect="horobetsu",
        period="1923",
        script_original="latin",
        orthography_system="chiri_1923_latin",
    ),
    "ud_ainu_kanazawa1898": UDSourceSpec(
        source_id="ud_ainu_kanazawa1898",
        filename="ain_kanazawa-ud-train.conllu",
        id_prefix="AIN-KANA1898",
        dialect="saru",
        period="1898",
        script_original="latin",
        orthography_system="kanazawa_1898_latin",
    ),
    "ud_ainu_cyrillic1875": UDSourceSpec(
        source_id="ud_ainu_cyrillic1875",
        filename="ain_cyrillic-ud-test.conllu",
        id_prefix="AIN-DOBR1875",
        dialect="sakhalin",
        period="1875",
        script_original="cyrillic",
        orthography_system="dobrotvorsky_1875_cyrillic",
    ),
}


def _parse_conllu_blocks(path: Path) -> list[dict]:
    blocks: list[dict] = []
    meta: dict[str, list[str]] = {}
    tokens: list[dict[str, str]] = []

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            if tokens or meta:
                blocks.append({"meta": meta, "tokens": tokens})
                meta = {}
                tokens = []
            continue
        if line.startswith("#"):
            if "=" in line:
                k, v = line[1:].split("=", 1)
                meta.setdefault(k.strip(), []).append(v.strip())
            continue
        cols = line.split("\t")
        if len(cols) >= 10:
            tokens.append(
                {
                    "id": cols[0],
                    "form": cols[1],
                    "lemma": cols[2],
                    "upos": cols[3],
                    "xpos": cols[4],
                    "feats": cols[5],
                    "misc": cols[9],
                }
            )
    if tokens or meta:
        blocks.append({"meta": meta, "tokens": tokens})
    return blocks


def _assemble_word_groups(tokens: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    groups: list[list[dict[str, str]]] = []
    cur: list[dict[str, str]] = []

    for tok in tokens:
        tid = tok["id"]
        if "-" in tid or "." in tid:
            continue
        if tok["upos"] == "PUNCT":
            if cur:
                groups.append(cur)
                cur = []
            continue
        cur.append(tok)
        if "SpaceAfter=No" not in tok["misc"]:
            groups.append(cur)
            cur = []

    if cur:
        groups.append(cur)
    return groups


def _join_group_with_typed_boundaries(
    group: list[dict[str, str]],
    normalizer: AinuOrthographyNormalizer,
    orthography_system: str,
) -> tuple[str, str, str, str]:
    raw_word = "".join(t["form"] for t in group)
    norm_full = normalizer.normalize(raw_word, orthography_system=orthography_system).text_norm

    norm_pieces: list[str] = []
    gloss_pieces: list[str] = []
    seps: list[str] = []

    for idx, tok in enumerate(group):
        p_norm = normalizer.normalize(tok["form"], orthography_system=orthography_system).text_norm
        norm_pieces.append(p_norm)
        lemma = tok["lemma"] if tok["lemma"] not in ("_", "") else p_norm
        upos = tok["upos"]
        gloss_pieces.append(f"{lemma}.{upos}" if upos not in ("_", "") else lemma)

        if idx < len(group) - 1:
            nxt_lemma = group[idx + 1]["lemma"]
            is_clitic = lemma.endswith("=") or nxt_lemma.startswith("=")
            seps.append("=" if is_clitic else "-")

    seg_parts: list[str] = []
    gloss_parts: list[str] = []
    for idx, (p, g) in enumerate(zip(norm_pieces, gloss_pieces, strict=True)):
        seg_parts.append(p)
        gloss_parts.append(g)
        if idx < len(seps):
            seg_parts.append(seps[idx])
            gloss_parts.append(seps[idx])

    return raw_word, norm_full, "".join(seg_parts), "".join(gloss_parts)


class UDAinuConnector:
    """CoNLL-U connector for a single registered UD-Ainu source."""

    def __init__(
        self,
        source_id: str = "ud_ainu_chiri1923",
        raw_dir: Path = DEFAULT_RAW_DIR,
        normalizer: AinuOrthographyNormalizer | None = None,
    ) -> None:
        if source_id not in UD_SOURCE_SPECS:
            raise ValueError(f"Unsupported UD source_id '{source_id}'. Expected one of {sorted(UD_SOURCE_SPECS)}")
        self.spec = UD_SOURCE_SPECS[source_id]
        self.source_id = self.spec.source_id
        self.raw_dir = raw_dir
        self.normalizer = normalizer or AinuOrthographyNormalizer()

    def _resolve_doc_id(self, meta: dict[str, list[str]], current_section: str) -> tuple[str, str]:
        if "title" in meta and meta["title"]:
            current_section = meta["title"][0]
        elif "page" in meta and meta["page"] and self.source_id == "ud_ainu_cyrillic1875":
            current_section = f"p{meta['page'][0]}"

        if self.source_id == "ud_ainu_chiri1923":
            sent_id = (meta.get("sent_id") or [""])[0]
            m = re.match(r"^([A-Za-z]+_\d+)", sent_id)
            if m:
                return f"chiri1923_{m.group(1)}", current_section
            return "chiri1923_misc", current_section

        if self.source_id == "ud_ainu_kanazawa1898":
            sec = current_section or "misc"
            return f"kanazawa1898_sec_{sec}", current_section

        sec = current_section or "p0"
        return f"dobrotvorsky1875_{sec}", current_section

    def load_units(self) -> list[AinuUnit]:
        fpath = self.raw_dir / self.spec.filename
        if not fpath.exists():
            return []

        units: list[AinuUnit] = []
        line_counters: dict[str, int] = {}
        uid = 0
        current_section = ""

        for block in _parse_conllu_blocks(fpath):
            meta = block["meta"]
            tokens = block["tokens"]
            doc_id, current_section = self._resolve_doc_id(meta, current_section)

            raw_text = " ".join(meta.get("text", [])).strip()
            if not raw_text:
                raw_text = " ".join(t["form"] for t in tokens if "-" not in t["id"] and "." not in t["id"]).strip()
            if not raw_text:
                continue

            trans_en = " ".join(meta.get("text_en", [])).strip()
            trans_ja = "".join(meta.get("text_ja", meta.get("text_jp", []))).strip()

            groups = _assemble_word_groups(tokens)
            word_tuples = [
                _join_group_with_typed_boundaries(g, self.normalizer, self.spec.orthography_system)
                for g in groups
            ]

            sent_norm = self.normalizer.normalize(raw_text, orthography_system=self.spec.orthography_system)
            if not sent_norm.text_norm:
                continue
            sent_mseg = " ".join(wt[2] for wt in word_tuples if wt[2])
            sent_gloss = " ".join(wt[3] for wt in word_tuples if wt[3])

            line_counters[doc_id] = line_counters.get(doc_id, 0) + 1
            uid += 1
            units.append(
                AinuUnit(
                    id=f"{self.spec.id_prefix}-{uid:05d}",
                    source_id=self.source_id,
                    doc_id=doc_id,
                    line_num=line_counters[doc_id],
                    dialect=self.spec.dialect,
                    period=self.spec.period,
                    script_original=self.spec.script_original,
                    text_original=sent_norm.text_original,
                    text_translit=sent_norm.text_translit,
                    text_norm=sent_norm.text_norm,
                    morph_seg=sent_mseg,
                    gloss=sent_gloss,
                    gloss_status="attested",
                    boundary_gold_level="full_gold" if ("=" in sent_mseg and "-" in sent_mseg) else ("partial_gold_clitic" if "=" in sent_mseg else "unsegmented"),
                    translation_en=trans_en,
                    translation_ja=trans_ja,
                    unit_type="sentence",
                    confidence="high",
                    rules_version=sent_norm.rules_version,
                )
            )

            for raw_w, norm_w, mseg_w, gloss_w in word_tuples:
                if not norm_w or " " in norm_w or not mseg_w:
                    continue
                if not verify_surface_alignment(norm_w, mseg_w):
                    continue
                parsed = parse_morph_seg(mseg_w)
                w_norm_res = self.normalizer.normalize(raw_w, orthography_system=self.spec.orthography_system)
                line_counters[doc_id] += 1
                uid += 1
                units.append(
                    AinuUnit(
                        id=f"{self.spec.id_prefix}-{uid:05d}",
                        source_id=self.source_id,
                        doc_id=doc_id,
                        line_num=line_counters[doc_id],
                        dialect=self.spec.dialect,
                        period=self.spec.period,
                        script_original=self.spec.script_original,
                        text_original=raw_w,
                        text_translit=w_norm_res.text_translit,
                        text_norm=norm_w,
                        morph_seg=parsed.morph_seg,
                        gloss=gloss_w,
                        gloss_status="attested",
                        boundary_gold_level=parsed.gold_level,
                        translation_en="",
                        translation_ja="",
                        unit_type="word",
                        confidence="high",
                        rules_version=w_norm_res.rules_version,
                    )
                )

        return units
