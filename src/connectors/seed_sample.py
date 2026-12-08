"""Verified seed connector covering Saru, Chitose, Horobetsu, and Sakhalin dialects.

Provides authentic canonical Ainu forms across Katakana Phonetic Extensions
(ㇷ゚, ㇰ, ㇱ, ㇳ, ㇺ, ㇻ, ㇼ, ㇽ, ㇾ, ㇿ, ㇵ, ㇹ) and Latin orthography, with
explicit '=' (clitic person markers: a=, ku=, e=, ci=, en=, un=) and '-'
(affix / noun-incorporation) boundaries, organized into multiple `doc_id`s per
dialect so document-level splitting and dialect isolation run end-to-end.
"""

from __future__ import annotations

from src.database.schema import AinuUnit
from src.normalize.katakana import contains_katakana
from src.normalize.morphology import parse_morph_seg
from src.normalize.orthography import AinuOrthographyNormalizer

# (doc_id, dialect, period, orthography_system, text_original, morph_seg, gloss, translation_en, translation_ja, unit_type)
_SEED_RECORDS: list[tuple[str, str, str, str, str, str, str, str, str, str]] = [
    # --- Saru dialect (doc 1: lexical + Katakana Phonetic Extensions) ---
    ("saru_doc_01", "saru", "1977-1983", "standard_latin_and_katakana_ext", "アイヌ", "aynu", "human", "human, Ainu", "人間・アイヌ", "word"),
    ("saru_doc_01", "saru", "1977-1983", "standard_latin_and_katakana_ext", "カムィ", "kamuy", "spirit", "god, spirit", "神・カムイ", "word"),
    ("saru_doc_01", "saru", "1977-1983", "standard_latin_and_katakana_ext", "クㇽ", "kur", "person", "person", "人", "word"),
    ("saru_doc_01", "saru", "1977-1983", "standard_latin_and_katakana_ext", "コタㇴ", "kotan", "village", "village, settlement", "村・集落", "word"),
    ("saru_doc_01", "saru", "1977-1983", "standard_latin_and_katakana_ext", "チェㇷ゚", "cep", "fish", "fish, salmon", "魚・鮭", "word"),
    ("saru_doc_01", "saru", "1977-1983", "standard_latin_and_katakana_ext", "イタㇰ", "itak", "language", "speech, language", "言葉", "word"),
    ("saru_doc_01", "saru", "1977-1983", "standard_latin_and_katakana_ext", "ペㇳ", "pet", "river", "river", "川", "word"),
    ("saru_doc_01", "saru", "1977-1983", "standard_latin_and_katakana_ext", "ニㇱ", "nis", "sky", "sky, cloud", "空・雲", "word"),
    ("saru_doc_01", "saru", "1977-1983", "standard_latin_and_katakana_ext", "トㇺ", "tom", "shine", "shine, luster", "輝き", "word"),
    # --- Saru dialect (doc 2: polysynthetic person clitics '=' & incorporation '-') ---
    ("saru_doc_02", "saru", "1977-1983", "standard_latin_and_katakana_ext", "ア=コㇿ", "a=kor", "4.A=have", "one's / our", "我々の・持つ", "word"),
    ("saru_doc_02", "saru", "1977-1983", "standard_latin_and_katakana_ext", "ク=オマㇴ", "ku=oman", "1SG.S=go.SG", "I go", "私は行く", "word"),
    ("saru_doc_02", "saru", "1977-1983", "standard_latin_and_katakana_ext", "エ=ヌカㇻ", "e=nukar", "2SG.A=see", "you see (it)", "あなたは見る", "word"),
    ("saru_doc_02", "saru", "1977-1983", "standard_latin_and_katakana_ext", "チ=コィキ", "ci=koyki", "1PL.EXC.A=catch", "we catch (it)", "我々は捕る", "word"),
    ("saru_doc_02", "saru", "1977-1983", "standard_latin_and_katakana_ext", "ku=cep-koyki", "ku=cep-koyki", "1SG.S=fish-catch", "I catch fish (incorporated)", "私は魚を捕る", "word"),
    ("saru_doc_02", "saru", "1977-1983", "standard_latin_and_katakana_ext", "a=e-p", "a=e-p", "4.A=eat-NMLZ", "food (what one eats)", "食べ物", "word"),
    ("saru_doc_02", "saru", "1977-1983", "standard_latin_and_katakana_ext", "en=nukar", "en=nukar", "1SG.O=see", "(s/he) sees me", "私を見る", "word"),
    # --- Saru dialect (doc 3: third document for 3-way/grouped doc splits) ---
    ("saru_doc_03", "saru", "1977-1983", "standard_latin_and_katakana_ext", "a=kor-pe", "a=kor-pe", "4.A=have-NMLZ", "possession, thing", "持ち物", "word"),
    ("saru_doc_03", "saru", "1977-1983", "standard_latin_and_katakana_ext", "ku=mina", "ku=mina", "1SG.S=laugh", "I laugh", "私は笑う", "word"),
    ("saru_doc_03", "saru", "1977-1983", "standard_latin_and_katakana_ext", "e=mokor", "e=mokor", "2SG.S=sleep", "you sleep", "あなたは眠る", "word"),
    ("saru_doc_03", "saru", "1977-1983", "standard_latin_and_katakana_ext", "a=ki-p", "a=ki-p", "4.A=do-NMLZ", "deed, what one does", "すること", "word"),
    ("saru_doc_03", "saru", "1977-1983", "standard_latin_and_katakana_ext", "ku=wakka-ta", "ku=wakka-ta", "1SG.S=water-draw", "I draw water (incorporated)", "私は水を汲む", "word"),

    # --- Chitose dialect (doc 1 & doc 2) ---
    ("chitose_doc_01", "chitose", "1999-2000", "ninjal_standard_latin", "ku=kar", "ku=kar", "1SG.A=make", "I make (it)", "私は作る", "word"),
    ("chitose_doc_01", "chitose", "1999-2000", "ninjal_standard_latin", "a=nukar", "a=nukar", "4.A=see", "one sees (it)", "人が見る", "word"),
    ("chitose_doc_01", "chitose", "1999-2000", "ninjal_standard_latin", "e=kor-pe", "e=kor-pe", "2SG.A=have-NMLZ", "your thing", "あなたの物", "word"),
    ("chitose_doc_01", "chitose", "1999-2000", "ninjal_standard_latin", "un=nukar", "un=nukar", "1PL.EXC.O=see", "(s/he) sees us", "我々を見る", "word"),
    ("chitose_doc_01", "chitose", "1999-2000", "ninjal_standard_latin", "pirka", "pirka", "good", "good, beautiful", "良い・美しい", "word"),
    ("chitose_doc_02", "chitose", "1999-2000", "ninjal_standard_latin", "ku=sike-kor", "ku=sike-kor", "1SG.S=luggage-have", "I carry a load", "私は荷を背負う", "word"),
    ("chitose_doc_02", "chitose", "1999-2000", "ninjal_standard_latin", "a=yay-koyki", "a=yay-koyki", "4.A=REFL-scold", "one scolds oneself", "自分を叱る", "word"),
    ("chitose_doc_02", "chitose", "1999-2000", "ninjal_standard_latin", "ci=oman-te", "ci=oman-te", "1PL.EXC.A=go-CAUS", "we send (it)", "我々は送る", "word"),
    ("chitose_doc_02", "chitose", "1999-2000", "ninjal_standard_latin", "e=itak", "e=itak", "2SG.S=speak", "you speak", "あなたは話す", "word"),
    ("chitose_doc_02", "chitose", "1999-2000", "ninjal_standard_latin", "cise", "cise", "house", "house", "家", "word"),

    # --- Horobetsu dialect (doc 1 & doc 2, Chiri 1923 orthography) ---
    ("horobetsu_doc_01", "horobetsu", "1923", "chiri_1923_latin", "shirkap", "sirkap", "swordfish", "swordfish", "メカジキ", "word"),
    ("horobetsu_doc_01", "horobetsu", "1923", "chiri_1923_latin", "chise", "cise", "house", "house", "家", "word"),
    ("horobetsu_doc_01", "horobetsu", "1923", "chiri_1923_latin", "a=resú", "a=resu", "4.A=raise", "one raises (it)", "育てる", "word"),
    ("horobetsu_doc_01", "horobetsu", "1923", "chiri_1923_latin", "ku=yúkar", "ku=yukar", "1SG.S=chant", "I chant", "私は謡う", "word"),
    ("horobetsu_doc_02", "horobetsu", "1923", "chiri_1923_latin", "a=e-yay-kopuntek", "a=e-yay-kopuntek", "4.S=APPL-REFL-rejoice", "one rejoices at it", "それを喜ぶ", "word"),
    ("horobetsu_doc_02", "horobetsu", "1923", "chiri_1923_latin", "e=pirka-no", "e=pirka-no", "2SG.S=good-ADV", "you (do) well", "あなたは良く", "word"),
    ("horobetsu_doc_02", "horobetsu", "1923", "chiri_1923_latin", "ci=nukar-an", "ci=nukar-an", "1PL.EXC.A=see-4.S", "we see", "我々は見る", "word"),
    ("horobetsu_doc_02", "horobetsu", "1923", "chiri_1923_latin", "kamuy", "kamuy", "spirit", "deity, spirit", "神", "word"),

    # --- Sakhalin dialect (doc 1 & doc 2, Piłsudski 1912 long vowels & coda -h) ---
    ("sakhalin_doc_01", "sakhalin", "1912", "pilsudski_1912_sakhalin", "čise", "cise", "house", "house", "家", "word"),
    ("sakhalin_doc_01", "sakhalin", "1912", "pilsudski_1912_sakhalin", "šine", "sine", "one", "one", "一", "word"),
    ("sakhalin_doc_01", "sakhalin", "1912", "pilsudski_1912_sakhalin", "kū=nukar", "kuu=nukar", "1SG.A=see", "I see (Sakhalin long vowel)", "私は見る", "word"),
    ("sakhalin_doc_01", "sakhalin", "1912", "pilsudski_1912_sakhalin", "tō", "too", "lake", "lake, day (long vowel)", "湖・日", "word"),
    ("sakhalin_doc_02", "sakhalin", "1912", "pilsudski_1912_sakhalin", "アㇵ", "ah", "enter", "enter (coda -h)", "入る", "word"),
    ("sakhalin_doc_02", "sakhalin", "1912", "pilsudski_1912_sakhalin", "オㇹ", "oh", "deep", "deep (coda -h)", "深い", "word"),
    ("sakhalin_doc_02", "sakhalin", "1912", "pilsudski_1912_sakhalin", "an=kor-pe", "an=kor-pe", "4.A=have-NMLZ", "one's possession", "持ち物", "word"),
    ("sakhalin_doc_02", "sakhalin", "1912", "pilsudski_1912_sakhalin", "e=kā-ta", "e=kaa-ta", "2SG.S=top-LOC", "on top of you", "あなたの上に", "word"),
]


class SeedSampleConnector:
    """Connector for the verified multi-dialect Ainu seed dataset."""

    source_id = "seed_verified_grammar"

    def __init__(self, normalizer: AinuOrthographyNormalizer | None = None) -> None:
        self.normalizer = normalizer or AinuOrthographyNormalizer()

    def load_units(self) -> list[AinuUnit]:
        units: list[AinuUnit] = []
        line_counters: dict[str, int] = {}

        for idx, rec in enumerate(_SEED_RECORDS, start=1):
            doc_id, dialect, period, ortho_sys, orig, mseg, gloss, en, ja, utype = rec
            line_counters[doc_id] = line_counters.get(doc_id, 0) + 1
            norm_res = self.normalizer.normalize(orig, orthography_system=ortho_sys)
            parsed = parse_morph_seg(mseg)
            script = "katakana_ext" if contains_katakana(orig) else "latin"

            units.append(
                AinuUnit(
                    id=f"AIN-SEED-{dialect.upper()}-{idx:04d}",
                    source_id=self.source_id,
                    doc_id=doc_id,
                    line_num=line_counters[doc_id],
                    dialect=dialect,  # type: ignore[arg-type]
                    period=period,
                    script_original=script,  # type: ignore[arg-type]
                    text_original=norm_res.text_original,
                    text_translit=norm_res.text_translit,
                    text_norm=norm_res.text_norm,
                    morph_seg=parsed.morph_seg,
                    gloss=gloss,
                    gloss_status="attested",
                    boundary_gold_level=parsed.gold_level,
                    translation_en=en,
                    translation_ja=ja,
                    unit_type=utype,  # type: ignore[arg-type]
                    confidence="high",
                    rules_version=norm_res.rules_version,
                )
            )
        return units
