"""Comprehensive test suite for Ainu NLP Legacy pipeline."""

from __future__ import annotations

import csv
import json
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.connectors.base import LicenseGate
from src.connectors.seed_sample import SeedSampleConnector
from src.database.build_db import build_database, deduplicate_units
from src.database.schema import AinuUnit
from src.dataset.build_cldf import build_cldf
from src.dataset.build_parquet import build_parquet_bundle
from src.evaluation.splits_and_stats import build_splits_and_stats
from src.evaluation.tokenization_probe import run_probe
from src.normalize.katakana import katakana_to_latin, latin_to_katakana, validate_roundtrip
from src.normalize.morphology import parse_morph_seg, verify_surface_alignment
from src.normalize.orthography import AinuOrthographyNormalizer


# ---------------------------------------------------------------------------
# 1. Katakana Phonetic Extensions <-> Latin & Round-Trip Validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kat,expected_lat",
    [
        ("アㇷ゚", "ap"),
        ("チェㇷ゚", "cep"),
        ("イタㇰ", "itak"),
        ("ニㇱ", "nis"),
        ("ペㇳ", "pet"),
        ("トㇺ", "tom"),
        ("クㇽ", "kur"),
        ("エ=ヌカㇻ", "e=nukar"),
        ("ア=コㇿ", "a=kor"),
        ("アㇵ", "ah"),
        ("オㇹ", "oh"),
        ("カムィ", "kamuy"),
        ("アィヌ", "aynu"),
        ("アイヌ", "ainu"),
        ("ク=オマㇴ", "ku=oman"),
        ("チ=コィキ", "ci=koyki"),
    ],
)
def test_katakana_extended_to_latin(kat: str, expected_lat: str) -> None:
    assert katakana_to_latin(kat) == expected_lat


@pytest.mark.parametrize(
    "latin_word",
    [
        "aynu",
        "kamuy",
        "cep",
        "itak",
        "nis",
        "pet",
        "tom",
        "kur",
        "a=kor",
        "ku=oman",
        "e=nukar",
        "ci=koyki",
        "ku=cep-koyki",
        "a=e-p",
        "ah",
        "oh",
    ],
)
def test_latin_katakana_roundtrip_exact(latin_word: str) -> None:
    rep = validate_roundtrip(latin_word, direction="lat2kat2lat")
    assert rep.is_exact_match, f"Roundtrip failed: {rep}"


@pytest.mark.parametrize(
    "kat_word",
    [
        "チェㇷ゚",
        "イタㇰ",
        "ニㇱ",
        "ペㇳ",
        "トㇺ",
        "クㇽ",
        "ア=コㇿ",
        "エ=ヌカㇻ",
        "アㇵ",
        "オㇹ",
        "カムィ",
    ],
)
def test_katakana_latin_katakana_roundtrip_exact(kat_word: str) -> None:
    rep = validate_roundtrip(kat_word, direction="kat2lat2kat")
    assert rep.is_exact_match, f"Katakana roundtrip failed: {rep}"


def test_sakhalin_long_vowel_roundtrip() -> None:
    assert katakana_to_latin("トー") == "too"
    rep = validate_roundtrip("kuu=nukar", direction="lat2kat2lat", use_long_vowel_mark=True)
    assert rep.is_exact_match


# ---------------------------------------------------------------------------
# 2. Five Immutable Layers, Unicode NFC & Versioned Rules
# ---------------------------------------------------------------------------
def test_original_layer_never_overwritten_and_nfc_enforced() -> None:
    norm = AinuOrthographyNormalizer()
    # NFD decomposed acute accent + mixed case + ch/sh
    nfd_input = unicodedata.normalize("NFD", "Chise a=resú")
    res = norm.normalize(nfd_input, orthography_system="chiri_1923_latin")

    assert res.text_original == nfd_input.strip()
    assert unicodedata.is_normalized("NFC", res.text_translit)
    assert unicodedata.is_normalized("NFC", res.text_norm)
    assert res.text_norm == "cise aresu"
    assert res.text_norm_with_boundaries == "cise a=resu"
    assert "C01" in res.applied_rule_ids
    assert "C08" in res.applied_rule_ids


# ---------------------------------------------------------------------------
# 3. Polysynthetic Morphology: '=' Clitic vs '-' Affix Boundaries
# ---------------------------------------------------------------------------
def test_clitic_and_affix_boundaries_preserved() -> None:
    parsed = parse_morph_seg("ku=cep-koyki")
    assert parsed.surface == "kucepkoyki"
    assert parsed.segments == ("ku", "cep", "koyki")
    assert parsed.clitic_boundaries == frozenset({2})
    assert parsed.affix_boundaries == frozenset({5})
    assert parsed.all_boundaries == frozenset({2, 5})
    assert parsed.gold_level == "full_gold"
    assert verify_surface_alignment("kucepkoyki", "ku=cep-koyki")


def test_partial_gold_clitic_only() -> None:
    parsed = parse_morph_seg("a=kor")
    assert parsed.clitic_boundaries == frozenset({1})
    assert parsed.affix_boundaries == frozenset()
    assert parsed.gold_level == "partial_gold_clitic"


# ---------------------------------------------------------------------------
# 4. Deduplication & License Gate
# ---------------------------------------------------------------------------
def test_deduplication_within_doc_and_dialect() -> None:
    units = SeedSampleConnector().load_units()
    doubled = units + [units[0]]
    kept, report = deduplicate_units(doubled)
    assert len(kept) == len(units)
    assert report["duplicates_removed"] == 1


def test_license_gate_blocks_unverified_sources() -> None:
    gate = LicenseGate()
    assert gate.is_redistributable("seed_verified_grammar") is True
    assert gate.is_redistributable("ninjal_ainu_folklore") is False
    assert gate.is_redistributable("ud_ainu_nam2020") is False
    assert gate.is_redistributable("ud_ainu_kagake_edo") is False

    dummy_blocked = AinuUnit(
        id="AIN-NINJAL-TEST-0001",
        source_id="ninjal_ainu_folklore",
        doc_id="ninjal_doc_1",
        line_num=1,
        dialect="saru",
        period="1977-1983",
        script_original="latin",
        text_original="ku=oman",
        text_translit="ku=oman",
        text_norm="kuoman",
        morph_seg="ku=oman",
        gloss="1SG.S=go",
    )
    allowed, blocked = gate.filter_redistributable([dummy_blocked])
    assert allowed == []
    assert blocked == {"ninjal_ainu_folklore": 1}


# ---------------------------------------------------------------------------
# 5. End-to-End Pipeline: DB -> Document Splits -> CLDF -> Parquet -> Probe
# ---------------------------------------------------------------------------
def test_end_to_end_pipeline(tmp_path: Path) -> None:
    db_dir = tmp_path / "database"
    summary = build_database(connectors=[SeedSampleConnector()], out_dir=db_dir)
    assert summary["deduplication"]["kept_units"] >= 40
    csv_path = db_dir / "ainu_units.csv"

    # Splits: zero doc overlap & zero dialect mixing (write strictly to tmp_path)
    splits_file = tmp_path / "splits.json"
    stats_file = tmp_path / "stats.json"
    stats, splits = build_splits_and_stats(
        csv_path=csv_path, seed=42, stats_out=stats_file, splits_out=splits_file
    )
    assert stats["morph_audit"]["mismatches"] == 0
    for dialect, dinfo in splits["dialects"].items():
        tr_docs = set(dinfo["train_doc_ids"])
        te_docs = set(dinfo["test_doc_ids"])
        assert tr_docs.isdisjoint(te_docs), f"Doc leakage in {dialect}"
        for u in dinfo["train_units"] + dinfo["test_units"]:
            assert u["dialect"] == dialect

    # CLDF export
    cldf_dir = tmp_path / "cldf"
    cldf_res = build_cldf(csv_path=csv_path, out_dir=cldf_dir)
    assert cldf_res["examples"] == summary["redistributable_units"]
    meta = json.loads((cldf_dir / "Generic-metadata.json").read_text(encoding="utf-8"))
    assert meta["dc:conformsTo"] == "http://cldf.clld.org/v1.0/terms.rdf#Generic"
    with (cldf_dir / "examples.csv").open("r", encoding="utf-8") as f:
        ex_rows = list(csv.DictReader(f))
    assert len(ex_rows) == cldf_res["examples"]

    # Parquet export (Option A: strictly separated 'text' and 'annotations' configs joined by unit_id)
    hf_dir = tmp_path / "hf_repo"
    pq_res = build_parquet_bundle(
        csv_path=csv_path, splits_path=splits_file, stats_path=stats_file, out_dir=hf_dir, single_license_sa=True
    )
    assert pq_res["published_units"] == summary["redistributable_units"]
    text_tbl = pq.read_table(hf_dir / "text" / "all.parquet")
    annot_tbl = pq.read_table(hf_dir / "annotations" / "all.parquet")
    assert text_tbl.num_rows == pq_res["published_units"]
    assert annot_tbl.num_rows == pq_res["published_units"]
    assert "morph_seg" not in text_tbl.column_names
    assert "text_original" not in annot_tbl.column_names
    assert "unit_id" in text_tbl.column_names and "unit_id" in annot_tbl.column_names
    assert (hf_dir / "combined_cc_by_sa" / "all.parquet").exists()

    # Tokenization probe (fast bootstrap for unit test)
    probe_out = tmp_path / "probe.json"
    probe = run_probe(
        csv_path=csv_path, splits_path=splits_file, out_path=probe_out, n_boot=100, n_mc=30, seed=42
    )
    assert probe["audit"]["mismatch_excluded"] == 0
    # Verify BPE sweep is strictly document-held-out AND zero exact text_norm overlap
    bpe = probe["document_heldout_bpe"]
    assert bpe["zero_doc_overlap"] is True
    assert bpe["zero_exact_text_norm_overlap"] is True
    assert set(bpe["train_doc_ids"]).isdisjoint(set(bpe["test_doc_ids"]))
    assert set(bpe["models"].keys()) == {"bpe_64", "bpe_128", "bpe_256", "bpe_512"}
    # Verify circular clitic oracle is separated under reference_upper_bounds with explicit warning
    oracle = probe["reference_upper_bounds"]["ainu_rule_clitic_oracle"]
    assert "CIRCULAR" in oracle["circularity_warning"]
    assert oracle["mba"]["f1"] > 0.0
    assert oracle["boundary_type_recall"]["clitic_eq_recall"] > 0.0
