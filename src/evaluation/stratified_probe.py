"""Stratified Morphological Tokenization Probe for Ainu v0.1.0.

Key methodological safeguards:
  1. Evaluation unit: unique word types per `(source_id, dialect, text_norm)` —
     same word-type unit as Cholón (n=641).
  2. Stratified by source/genre (reported separately, NO amalgamated global figure):
       - `ud_ainu_chiri1923`    (Horobetsu 1923, kamuy yukar verse; 3 poems -> word bootstrap ONLY, descriptive)
       - `ud_ainu_kanazawa1898` (Saru/Hokkaido 1898, conversation dictionary; 44 docs -> document cluster bootstrap)
  3. Stratified by morpheme count:
       - `monomorphemic` (`n_morphemes == 1`): fertility, tokens/char, over-segmentation rate
       - `polymorphemic` (`n_morphemes >= 2`): MBA-P/R/F1, Clitic(=)R, Affix(-)R, ΔF1 vs random
  4. Paired bootstrap differences (ΔMBA-F1, 95% CI) to substantiate tokenizer rankings
     (e.g., Llamacha/pos_quechua vs. XLM-R, mT5, o200k; XLM-R vs. o200k; o200k vs. cl100k).
  5. Document-held-out BPE sweep (V in {64, 128, 256, 512}) reported ONLY for Kanazawa
     (both WITH and WITHOUT train/test lexical overlap); Chiri BPE is explicitly marked
     degenerate (223 train types saturate before V=512, 1 held-out doc).
"""

from __future__ import annotations

import csv
import json
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
from transformers import AutoTokenizer

from src.connectors.base import LicenseGate
from src.evaluation.tokenization_probe import (
    LLM_TOKENIZER_ORDER,
    SimpleBPE,
    _boundaries_from_pieces,
    _hf_char_boundaries,
    _matched_random_baseline,
    _tiktoken_char_boundaries,
)
from src.normalize.morphology import parse_morph_seg, verify_surface_alignment

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "ainu_units.csv"
SPLITS_JSON = REPO_ROOT / "data" / "processed" / "splits" / "doc_splits_by_dialect.json"
OUT_JSON = REPO_ROOT / "data" / "processed" / "stratified_probe_v01.json"

MIN_CLUSTERS_FOR_CLUSTER_CI = 10

SOURCE_GENRE_LABELS = {
    "ud_ainu_chiri1923": "Horobetsu (1923) — kamuy yukar verse (3 poems, descriptive)",
    "ud_ainu_kanazawa1898": "Saru/Hokkaido (1898) — conversation dictionary (44 sections)",
    "ud_ainu_cyrillic1875": "Sakhalin (1875) — Dobrotvorsky Cyrillic texts",
    "seed_verified_grammar": "Multi-dialect verified grammar seed",
}

PAIRED_SPECS = [
    ("quberta_minus_xlmr", "Llamacha/pos_quechua", "xlm-roberta-base"),
    ("quberta_minus_mt5", "Llamacha/pos_quechua", "google/mt5-base"),
    ("quberta_minus_o200k", "Llamacha/pos_quechua", "o200k_base"),
    ("xlmr_minus_o200k", "xlm-roberta-base", "o200k_base"),
    ("o200k_minus_cl100k", "o200k_base", "cl100k_base"),
]


def load_typed_word_items(csv_path: Path = DB_CSV) -> list[dict[str, Any]]:
    gate = LicenseGate()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    items: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for r in rows:
        if not gate.is_redistributable(r["source_id"]):
            continue
        if r["unit_type"] != "word" or " " in r["text_norm"].strip():
            continue
        norm = unicodedata.normalize("NFC", r["text_norm"].strip())
        mseg = unicodedata.normalize("NFC", r["morph_seg"].strip())
        if not mseg or not verify_surface_alignment(norm, mseg):
            continue
        key = (r["source_id"], r["dialect"], norm)
        if key in seen:
            continue
        seen.add(key)
        parsed = parse_morph_seg(mseg)
        items.append(
            {
                "id": r["id"],
                "source_id": r["source_id"],
                "doc_id": r["doc_id"],
                "dialect": r["dialect"],
                "word": norm,
                "morph_seg": parsed.morph_seg,
                "n_morphemes": parsed.n_morphemes,
                "is_polymorphemic": parsed.n_morphemes >= 2,
                "gold_boundaries": set(parsed.all_boundaries),
                "clitic_boundaries": set(parsed.clitic_boundaries),
                "affix_boundaries": set(parsed.affix_boundaries),
            }
        )
    return items


def _bootstrap_mean_ci(
    values: list[float], doc_ids: list[str], n_boot: int = 2000, seed: int = 42
) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0, "n_clusters": 0, "mean": 0.0, "ci_method": "none", "ci95": [0.0, 0.0]}

    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(arr.mean())

    clusters_map: dict[str, list[int]] = defaultdict(list)
    for i, did in enumerate(doc_ids):
        clusters_map[did].append(i)
    n_c = len(clusters_map)

    rng_w = np.random.default_rng(seed)
    if n == 1:
        w_lo = w_hi = mean_val
    else:
        w_idx = rng_w.integers(0, n, size=(n_boot, n))
        w_lo, w_hi = np.percentile(arr[w_idx].mean(axis=1), [2.5, 97.5])
    word_ci = [round(float(w_lo), 4), round(float(w_hi), 4)]

    if n_c >= MIN_CLUSTERS_FOR_CLUSTER_CI:
        c_sums = np.asarray([arr[idxs].sum() for idxs in clusters_map.values()], dtype=np.float64)
        c_lens = np.asarray([len(idxs) for idxs in clusters_map.values()], dtype=np.float64)
        rng_c = np.random.default_rng(seed)
        c_idx = rng_c.integers(0, n_c, size=(n_boot, n_c))
        c_means = c_sums[c_idx].sum(axis=1) / c_lens[c_idx].sum(axis=1)
        c_lo, c_hi = np.percentile(c_means, [2.5, 97.5])
        cluster_ci: list[float] | None = [round(float(c_lo), 4), round(float(c_hi), 4)]
        return {
            "n": n,
            "n_clusters": n_c,
            "mean": round(mean_val, 4),
            "ci_method": "document_cluster_bootstrap",
            "ci95": cluster_ci,
            "word_ci95": word_ci,
        }

    return {
        "n": n,
        "n_clusters": n_c,
        "mean": round(mean_val, 4),
        "ci_method": f"word_bootstrap_only ({n_c} docs, descriptive)",
        "ci95": word_ci,
        "cluster_ci95": None,
    }


def _bootstrap_mba_ci(
    tp_list: list[int],
    fp_list: list[int],
    fn_list: list[int],
    doc_ids: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    tp = np.asarray(tp_list, dtype=np.float64)
    fp = np.asarray(fp_list, dtype=np.float64)
    fn = np.asarray(fn_list, dtype=np.float64)
    n = len(tp)

    stp, sfp, sfn = float(tp.sum()), float(fp.sum()), float(fn.sum())
    p = stp / (stp + sfp) if (stp + sfp) > 0 else 0.0
    r = stp / (stp + sfn) if (stp + sfn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    clusters_map: dict[str, list[int]] = defaultdict(list)
    for i, did in enumerate(doc_ids):
        clusters_map[did].append(i)
    n_c = len(clusters_map)

    # Word bootstrap CI
    rng_w = np.random.default_rng(seed)
    if n <= 1:
        wf1_lo = wf1_hi = f1
    else:
        w_idx = rng_w.integers(0, n, size=(n_boot, n))
        wtp, wfp, wfn = tp[w_idx].sum(axis=1), fp[w_idx].sum(axis=1), fn[w_idx].sum(axis=1)
        wp = np.divide(wtp, wtp + wfp, out=np.zeros_like(wtp), where=(wtp + wfp) > 0)
        wr = np.divide(wtp, wtp + wfn, out=np.zeros_like(wtp), where=(wtp + wfn) > 0)
        wf1 = np.divide(2 * wp * wr, wp + wr, out=np.zeros_like(wp), where=(wp + wr) > 0)
        wf1_lo, wf1_hi = np.percentile(wf1, [2.5, 97.5])
    word_f1_ci = [round(float(wf1_lo), 4), round(float(wf1_hi), 4)]

    if n_c >= MIN_CLUSTERS_FOR_CLUSTER_CI:
        c_tp = np.asarray([tp[idxs].sum() for idxs in clusters_map.values()], dtype=np.float64)
        c_fp = np.asarray([fp[idxs].sum() for idxs in clusters_map.values()], dtype=np.float64)
        c_fn = np.asarray([fn[idxs].sum() for idxs in clusters_map.values()], dtype=np.float64)
        rng_c = np.random.default_rng(seed)
        c_idx = rng_c.integers(0, n_c, size=(n_boot, n_c))
        btp, bfp, bfn = c_tp[c_idx].sum(axis=1), c_fp[c_idx].sum(axis=1), c_fn[c_idx].sum(axis=1)
        bp = np.divide(btp, btp + bfp, out=np.zeros_like(btp), where=(btp + bfp) > 0)
        br = np.divide(btp, btp + bfn, out=np.zeros_like(btp), where=(btp + bfn) > 0)
        bf1 = np.divide(2 * bp * br, bp + br, out=np.zeros_like(bp), where=(bp + br) > 0)
        f1_lo, f1_hi = np.percentile(bf1, [2.5, 97.5])
        return {
            "n_clusters": n_c,
            "ci_method": "document_cluster_bootstrap",
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "f1_ci95": [round(float(f1_lo), 4), round(float(f1_hi), 4)],
            "f1_word_ci95": word_f1_ci,
            "total_tp": int(stp),
            "total_fp": int(sfp),
            "total_fn": int(sfn),
        }

    return {
        "n_clusters": n_c,
        "ci_method": f"word_bootstrap_only ({n_c} docs, descriptive)",
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "f1_ci95": word_f1_ci,
        "f1_cluster_ci95": None,
        "total_tp": int(stp),
        "total_fp": int(sfp),
        "total_fn": int(sfn),
    }


def _paired_bootstrap_f1_diff(
    tp_a: list[int], fp_a: list[int], fn_a: list[int],
    tp_b: list[int], fp_b: list[int], fn_b: list[int],
    doc_ids: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for MBA-F1(A) - MBA-F1(B) (cluster-bootstrap if >=10 docs, else word-bootstrap)."""
    tpa, fpa, fna = np.asarray(tp_a, dtype=np.float64), np.asarray(fp_a, dtype=np.float64), np.asarray(fn_a, dtype=np.float64)
    tpb, fpb, fnb = np.asarray(tp_b, dtype=np.float64), np.asarray(fp_b, dtype=np.float64), np.asarray(fn_b, dtype=np.float64)

    def _f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> float:
        stp, sfp, sfn = float(tp.sum()), float(fp.sum()), float(fn.sum())
        p = stp / (stp + sfp) if (stp + sfp) > 0 else 0.0
        r = stp / (stp + sfn) if (stp + sfn) > 0 else 0.0
        return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    def _bf1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, idx: np.ndarray) -> np.ndarray:
        s_tp, s_fp, s_fn = tp[idx].sum(axis=1), fp[idx].sum(axis=1), fn[idx].sum(axis=1)
        p = np.divide(s_tp, s_tp + s_fp, out=np.zeros_like(s_tp), where=(s_tp + s_fp) > 0)
        r = np.divide(s_tp, s_tp + s_fn, out=np.zeros_like(s_tp), where=(s_tp + s_fn) > 0)
        return np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)

    diff_point = _f1(tpa, fpa, fna) - _f1(tpb, fpb, fnb)

    clusters_map: dict[str, list[int]] = defaultdict(list)
    for i, did in enumerate(doc_ids):
        clusters_map[did].append(i)
    n_c = len(clusters_map)

    rng = np.random.default_rng(seed)
    if n_c >= MIN_CLUSTERS_FOR_CLUSTER_CI:
        ctpa = np.asarray([tpa[idxs].sum() for idxs in clusters_map.values()], dtype=np.float64)
        cfpa = np.asarray([fpa[idxs].sum() for idxs in clusters_map.values()], dtype=np.float64)
        cfna = np.asarray([fna[idxs].sum() for idxs in clusters_map.values()], dtype=np.float64)
        ctpb = np.asarray([tpb[idxs].sum() for idxs in clusters_map.values()], dtype=np.float64)
        cfpb = np.asarray([fpb[idxs].sum() for idxs in clusters_map.values()], dtype=np.float64)
        cfnb = np.asarray([fnb[idxs].sum() for idxs in clusters_map.values()], dtype=np.float64)
        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        diffs = _bf1(ctpa, cfpa, cfna, idx) - _bf1(ctpb, cfpb, cfnb, idx)
        method = "document_cluster_bootstrap"
    else:
        n = len(tpa)
        idx = rng.integers(0, n, size=(n_boot, n))
        diffs = _bf1(tpa, fpa, fna, idx) - _bf1(tpb, fpb, fnb, idx)
        method = f"word_bootstrap_only ({n_c} docs, descriptive)"

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "n_paired_types": len(tpa),
        "n_clusters": n_c,
        "ci_method": method,
        "diff_f1": round(diff_point, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "excludes_zero": bool((lo > 0) or (hi < 0)),
    }


def _eval_subset(
    items: list[dict[str, Any]],
    outputs: list[tuple[int, set[int], int]],
    n_boot: int,
    n_mc: int,
    seed: int,
) -> tuple[dict[str, Any], tuple[list[int], list[int], list[int]]]:
    doc_ids = [x["doc_id"] for x in items]
    fert = [float(o[0]) for o in outputs]
    tpc = [o[0] / max(1, len(x["word"])) for x, o in zip(items, outputs, strict=True)]
    overseg_rate = [1.0 if len(o[1]) > 0 else 0.0 for o in outputs]

    tp_l, fp_l, fn_l = [], [], []
    pred_bounds = []
    clitic_h = clitic_t = affix_h = affix_t = 0
    for x, (_, pb, _) in zip(items, outputs, strict=True):
        gb = x["gold_boundaries"]
        tp_l.append(len(gb & pb))
        fp_l.append(len(pb - gb))
        fn_l.append(len(gb - pb))
        pred_bounds.append(pb)
        clitic_h += len(x["clitic_boundaries"] & pb)
        clitic_t += len(x["clitic_boundaries"])
        affix_h += len(x["affix_boundaries"] & pb)
        affix_t += len(x["affix_boundaries"])

    mba = _bootstrap_mba_ci(tp_l, fp_l, fn_l, doc_ids, n_boot=n_boot, seed=seed)
    rand = _matched_random_baseline(items, pred_bounds, n_mc=n_mc, seed=seed)

    res = {
        "n_types": len(items),
        "n_docs": len(set(doc_ids)),
        "fertility": _bootstrap_mean_ci(fert, doc_ids, n_boot=n_boot, seed=seed),
        "tokens_per_char": _bootstrap_mean_ci(tpc, doc_ids, n_boot=n_boot, seed=seed),
        "fraction_with_internal_split": _bootstrap_mean_ci(overseg_rate, doc_ids, n_boot=n_boot, seed=seed),
        "mba": mba,
        "boundary_type_recall": {
            "clitic_eq_recall": round(clitic_h / max(1, clitic_t), 4),
            "clitic_eq_hits": clitic_h,
            "clitic_eq_total": clitic_t,
            "affix_hyphen_recall": round(affix_h / max(1, affix_t), 4),
            "affix_hyphen_hits": affix_h,
            "affix_hyphen_total": affix_t,
        },
        "random_baseline_matched_k": rand,
        "delta_f1_over_random": round(mba["f1"] - rand["f1_mean"], 4),
    }
    return res, (tp_l, fp_l, fn_l)


def _load_5_tokenizers() -> dict[str, tuple[str, Any]]:
    toks: dict[str, tuple[str, Any]] = {
        "o200k_base": ("tiktoken", tiktoken.get_encoding("o200k_base")),
        "cl100k_base": ("tiktoken", tiktoken.get_encoding("cl100k_base")),
    }
    for name in ("xlm-roberta-base", "google/mt5-base", "Llamacha/pos_quechua"):
        toks[name] = ("hf", AutoTokenizer.from_pretrained(name, use_fast=True))
    return toks


def run_stratified_probe(
    csv_path: Path = DB_CSV,
    splits_path: Path = SPLITS_JSON,
    out_path: Path = OUT_JSON,
    n_boot: int = 2000,
    n_mc: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    all_items = load_typed_word_items(csv_path)
    tokenizers = _load_5_tokenizers()

    tok_cache: dict[str, dict[str, tuple[int, set[int], int]]] = {}
    unique_words = sorted({x["word"] for x in all_items})
    for tname in LLM_TOKENIZER_ORDER:
        kind, tok = tokenizers[tname]
        tok_cache[tname] = {
            w: (_tiktoken_char_boundaries(tok, w) if kind == "tiktoken" else _hf_char_boundaries(tok, w))
            for w in unique_words
        }

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in all_items:
        by_source[x["source_id"]].append(x)

    source_reports: dict[str, Any] = {}
    for sid in ("ud_ainu_chiri1923", "ud_ainu_kanazawa1898", "ud_ainu_cyrillic1875", "seed_verified_grammar"):
        s_items = by_source.get(sid, [])
        if not s_items:
            continue
        mono = [x for x in s_items if not x["is_polymorphemic"]]
        poly = [x for x in s_items if x["is_polymorphemic"]]

        per_tok: dict[str, Any] = {}
        poly_arrays: dict[str, tuple[list[int], list[int], list[int]]] = {}
        for tname in LLM_TOKENIZER_ORDER:
            cache = tok_cache[tname]
            all_res, _ = _eval_subset(s_items, [cache[x["word"]] for x in s_items], n_boot, n_mc, seed)
            mono_res = _eval_subset(mono, [cache[x["word"]] for x in mono], n_boot, n_mc, seed)[0] if mono else None
            if poly:
                poly_res, poly_arr = _eval_subset(poly, [cache[x["word"]] for x in poly], n_boot, n_mc, seed)
                poly_arrays[tname] = poly_arr
            else:
                poly_res = None
            per_tok[tname] = {"all_types": all_res, "monomorphemic": mono_res, "polymorphemic": poly_res}

        # Paired bootstrap differences on polymorphemic types
        paired_poly: dict[str, Any] = {}
        if poly:
            poly_docs = [x["doc_id"] for x in poly]
            for pname, ta, tb in PAIRED_SPECS:
                tpa, fpa, fna = poly_arrays[ta]
                tpb, fpb, fnb = poly_arrays[tb]
                paired_poly[pname] = _paired_bootstrap_f1_diff(
                    tpa, fpa, fna, tpb, fpb, fnb, poly_docs, n_boot=n_boot, seed=seed
                )

        source_reports[sid] = {
            "genre_label": SOURCE_GENRE_LABELS.get(sid, sid),
            "n_unique_word_types": len(s_items),
            "n_documents": len({x["doc_id"] for x in s_items}),
            "n_monomorphemic": len(mono),
            "n_polymorphemic": len(poly),
            "polymorphemic_share": round(len(poly) / max(1, len(s_items)), 4),
            "mean_morphemes_per_type": round(float(np.mean([x["n_morphemes"] for x in s_items])), 4),
            "tokenizers": per_tok,
            "paired_polymorphemic_diffs": paired_poly,
        }

    # In-domain BPE sweep ONLY for Kanazawa (Chiri is explicitly marked degenerate: 223 train types, 1 test doc)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    bpe_by_source: dict[str, Any] = {
        "ud_ainu_chiri1923": {
            "status": "excluded_degenerate",
            "reason": "Only 223 training word types (bpe_256 and bpe_512 saturate identically) and 1 held-out test document; not a valid vocab-size sweep.",
        }
    }

    dinfo = splits["dialects"].get("saru")
    if dinfo:
        sid = "ud_ainu_kanazawa1898"
        tr_docs = set(dinfo["train_doc_ids"])
        te_docs = set(dinfo["test_doc_ids"])
        assert tr_docs.isdisjoint(te_docs)

        tr_words = [
            u["text_norm"]
            for u in dinfo["train_units"]
            if u["source_id"] == sid and u["unit_type"] == "word" and " " not in u["text_norm"]
        ]
        tr_word_set = set(tr_words)

        te_all_items: list[dict[str, Any]] = []
        seen_te: set[str] = set()
        for u in dinfo["test_units"]:
            if u["source_id"] != sid or u["unit_type"] != "word" or " " in u["text_norm"]:
                continue
            w = unicodedata.normalize("NFC", u["text_norm"].strip())
            mseg = unicodedata.normalize("NFC", u["morph_seg"].strip())
            if w in seen_te or not mseg or not verify_surface_alignment(w, mseg):
                continue
            seen_te.add(w)
            parsed = parse_morph_seg(mseg)
            te_all_items.append(
                {
                    "id": u["id"],
                    "source_id": sid,
                    "doc_id": u["doc_id"],
                    "dialect": "saru",
                    "word": w,
                    "morph_seg": parsed.morph_seg,
                    "n_morphemes": parsed.n_morphemes,
                    "is_polymorphemic": parsed.n_morphemes >= 2,
                    "gold_boundaries": set(parsed.all_boundaries),
                    "clitic_boundaries": set(parsed.clitic_boundaries),
                    "affix_boundaries": set(parsed.affix_boundaries),
                }
            )

        te_unseen_items = [x for x in te_all_items if x["word"] not in tr_word_set]
        te_all_poly = [x for x in te_all_items if x["is_polymorphemic"]]
        te_unseen_poly = [x for x in te_unseen_items if x["is_polymorphemic"]]

        models_out: dict[str, Any] = {}
        for vs in (64, 128, 256, 512):
            bpe = SimpleBPE(vocab_size=vs)
            bpe.train(tr_words)
            models_out[f"bpe_{vs}"] = {
                "heldout_all_with_overlap": _eval_subset(
                    te_all_items,
                    [(len(p := bpe.encode(x["word"])), _boundaries_from_pieces(p), 0) for x in te_all_items],
                    n_boot, n_mc, seed,
                )[0],
                "heldout_unseen_no_overlap": _eval_subset(
                    te_unseen_items,
                    [(len(p := bpe.encode(x["word"])), _boundaries_from_pieces(p), 0) for x in te_unseen_items],
                    n_boot, n_mc, seed,
                )[0],
                "heldout_all_polymorphemic": _eval_subset(
                    te_all_poly,
                    [(len(p := bpe.encode(x["word"])), _boundaries_from_pieces(p), 0) for x in te_all_poly],
                    n_boot, n_mc, seed,
                )[0] if te_all_poly else None,
                "heldout_unseen_polymorphemic": _eval_subset(
                    te_unseen_poly,
                    [(len(p := bpe.encode(x["word"])), _boundaries_from_pieces(p), 0) for x in te_unseen_poly],
                    n_boot, n_mc, seed,
                )[0] if te_unseen_poly else None,
            }

        bpe_by_source[sid] = {
            "status": "valid_sweep",
            "dialect": "saru",
            "n_train_tokens": len(tr_words),
            "n_train_unique_types": len(tr_word_set),
            "n_test_all_types": len(te_all_items),
            "n_test_unseen_types": len(te_unseen_items),
            "n_test_overlap_types": len(te_all_items) - len(te_unseen_items),
            "n_test_all_poly": len(te_all_poly),
            "n_test_unseen_poly": len(te_unseen_poly),
            "models": models_out,
        }

    payload = {
        "probe_version": "0.1.0-release",
        "evaluation_unit": "unique_word_types_per_source_and_dialect",
        "bootstrap_policy": f"document_cluster_bootstrap if n_clusters >= {MIN_CLUSTERS_FOR_CLUSTER_CI} else word_bootstrap_only (descriptive)",
        "bootstrap_resamples": n_boot,
        "seed": seed,
        "mt5_standalone_metaspace_fixed": True,
        "by_source": source_reports,
        "bpe_heldout_by_source": bpe_by_source,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    res = run_stratified_probe()
    for sid in ("ud_ainu_chiri1923", "ud_ainu_kanazawa1898"):
        sr = res["by_source"][sid]
        print(f"\n================ {sid}: {sr['genre_label']} ================")
        print(
            f"Types={sr['n_unique_word_types']} | Docs={sr['n_documents']} "
            f"| Mono={sr['n_monomorphemic']} | Poly={sr['n_polymorphemic']} ({sr['polymorphemic_share']*100:.1f}%) "
            f"| Mean morph/type={sr['mean_morphemes_per_type']:.3f}"
        )
        print("  --- POLYMORPHEMIC (n_morphemes >= 2) ---")
        for tn in LLM_TOKENIZER_ORDER:
            m = sr["tokenizers"][tn]["polymorphemic"]
            mb = m["mba"]
            br = m["boundary_type_recall"]
            print(
                f"    {tn:<22s} | Fert={m['fertility']['mean']:.3f} [{m['fertility']['ci95'][0]:.3f},{m['fertility']['ci95'][1]:.3f}] "
                f"| MBA-F1={mb['f1']:.4f} [{mb['f1_ci95'][0]:.4f},{mb['f1_ci95'][1]:.4f}] ({mb['ci_method']}) "
                f"| EqR={br['clitic_eq_recall']:.3f} HyR={br['affix_hyphen_recall']:.3f} | ΔR={m['delta_f1_over_random']:+.4f}"
            )
        print("  --- PAIRED BOOTSTRAP DIFFS (POLYMORPHEMIC ΔMBA-F1, 95% CI) ---")
        for pname, d in sr["paired_polymorphemic_diffs"].items():
            sig = "*" if d["excludes_zero"] else "ns"
            print(
                f"    {pname:<22s} | ΔF1={d['diff_f1']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] ({sig}; {d['ci_method']})"
            )


if __name__ == "__main__":
    main()
