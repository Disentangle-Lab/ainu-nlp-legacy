"""Morphological Tokenization Probe for Ainu (`ain` / `ainu1240`).

Aligned with Disentangle Lab's 5-tokenizer cross-linguistic probe (Cholón, Sechura,
Mochica, Puquina, Ainu) for direct comparability:
  1. Zero-shot LLM tokenizers (evaluated on full locked unique forms):
       - `o200k_base` (tiktoken)
       - `cl100k_base` (tiktoken)
       - `xlm-roberta-base` (Hugging Face SentencePiece, leading `▁` excluded)
       - `google/mt5-base` (Hugging Face SentencePiece, leading `▁` excluded)
       - `Llamacha/pos_quechua` (Hugging Face Quechua tokenizer)
  2. Document-held-out statistical BPE sweep (V in {64, 128, 256, 512}):
       - Trained STRICTLY on `train_doc_ids` and evaluated STRICTLY on held-out
         `test_doc_ids` (asserted zero document overlap, zero leakage).
  3. Reference upper bound / oracle (reported separately, NOT mixed with tokenizers):
       - `ainu_rule_clitic_oracle`: circular on `=` person-clitic boundaries;
         reported solely as a partial clitic upper bound.

Metrics (95% bootstrap CIs, n_boot=2000, seed=42):
  - Fertility (tokens/word) & Tokens/character
  - Morphological Boundary Accuracy (MBA: Precision, Recall, F1)
  - Separate Recall for clitic ('=') vs. affix/compound ('-') boundaries
  - Spearman rho(tokens, morphemes) & Partial Spearman rho(tokens, morphemes | char_len)
  - Matched-k Monte Carlo random-cut baseline + delta F1 over chance
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata, spearmanr, t as student_t

from src.connectors.base import LicenseGate
from src.normalize.morphology import parse_morph_seg, verify_surface_alignment

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "ainu_units.csv"
SPLITS_JSON = REPO_ROOT / "data" / "processed" / "splits" / "doc_splits_by_dialect.json"
OUT_JSON = REPO_ROOT / "data" / "processed" / "tokenization_probe.json"

LLM_TOKENIZER_ORDER = [
    "o200k_base",
    "cl100k_base",
    "xlm-roberta-base",
    "google/mt5-base",
    "Llamacha/pos_quechua",
]


# ---------------------------------------------------------------------------
# 1. Exact-Match Audited Single-Word Loader
# ---------------------------------------------------------------------------
def audit_and_lock_words(
    csv_path: Path = DB_CSV,
    redistributable_only: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit single-word Ainu units for exact NFC alignment and deduplicate by (dialect, text_norm)."""
    gate = LicenseGate()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    filtered = [r for r in rows if (not redistributable_only or gate.is_redistributable(r["source_id"]))]
    single_word = [r for r in filtered if r["unit_type"] == "word" and " " not in r["text_norm"].strip()]

    locked: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    excluded: list[dict[str, str]] = []
    dups = 0

    for r in single_word:
        norm = unicodedata.normalize("NFC", r["text_norm"].strip())
        mseg = unicodedata.normalize("NFC", r["morph_seg"].strip())
        if not mseg or not verify_surface_alignment(norm, mseg):
            excluded.append({"id": r["id"], "text_norm": norm, "morph_seg": mseg})
            continue
        key = (r["dialect"], norm)
        if key in seen:
            dups += 1
            continue
        seen.add(key)
        parsed = parse_morph_seg(mseg)
        locked.append(
            {
                "id": r["id"],
                "source_id": r["source_id"],
                "doc_id": r["doc_id"],
                "dialect": r["dialect"],
                "word": norm,
                "morph_seg": parsed.morph_seg,
                "segments": list(parsed.segments),
                "n_morphemes": parsed.n_morphemes,
                "gold_boundaries": set(parsed.all_boundaries),
                "clitic_boundaries": set(parsed.clitic_boundaries),
                "affix_boundaries": set(parsed.affix_boundaries),
                "gold_level": parsed.gold_level,
            }
        )

    audit = {
        "total_rows_scanned": len(filtered),
        "single_word_candidates": len(single_word),
        "locked_unique_dialect_forms": len(locked),
        "duplicates_collapsed": dups,
        "mismatch_excluded": len(excluded),
        "clitic_boundaries_total": sum(len(x["clitic_boundaries"]) for x in locked),
        "affix_boundaries_total": sum(len(x["affix_boundaries"]) for x in locked),
    }
    return locked, audit


# ---------------------------------------------------------------------------
# 2. Boundary Extraction (Offline BPE, Rule Oracle, tiktoken, HF SentencePiece/BPE)
# ---------------------------------------------------------------------------
def _boundaries_from_pieces(pieces: list[str]) -> set[int]:
    bounds: set[int] = set()
    pos = 0
    for p in pieces[:-1]:
        pos += len(p)
        bounds.add(pos)
    return bounds


class SimpleBPE:
    """Deterministic character-seeded BPE tokenizer."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.merges: list[tuple[str, str]] = []

    def train(self, words: list[str]) -> None:
        word_freqs = Counter(words)
        splits: dict[str, list[str]] = {w: list(w) for w in word_freqs}
        vocab = {ch for w in word_freqs for ch in w}
        self.merges = []

        while len(vocab) < self.vocab_size:
            pairs: Counter[tuple[str, str]] = Counter()
            for w, freq in word_freqs.items():
                toks = splits[w]
                for i in range(len(toks) - 1):
                    pairs[(toks[i], toks[i + 1])] += freq
            if not pairs:
                break
            best_pair, best_freq = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
            if best_freq < 2:
                break
            self.merges.append(best_pair)
            merged = best_pair[0] + best_pair[1]
            vocab.add(merged)
            for w in splits:
                toks = splits[w]
                nxt: list[str] = []
                i = 0
                while i < len(toks):
                    if i < len(toks) - 1 and toks[i] == best_pair[0] and toks[i + 1] == best_pair[1]:
                        nxt.append(merged)
                        i += 2
                    else:
                        nxt.append(toks[i])
                        i += 1
                splits[w] = nxt

    def encode(self, word: str) -> list[str]:
        toks = list(word)
        for a, b in self.merges:
            merged = a + b
            nxt: list[str] = []
            i = 0
            while i < len(toks):
                if i < len(toks) - 1 and toks[i] == a and toks[i + 1] == b:
                    nxt.append(merged)
                    i += 2
                else:
                    nxt.append(toks[i])
                    i += 1
            toks = nxt
        return toks


class AinuRuleCliticOracle:
    """Partial clitic upper bound (CIRCULAR on '=' person clitics; NOT a comparable tokenizer)."""

    PERSON_CLITICS = ("kuu", "eci", "ku", "ci", "en", "un", "an", "a", "e")
    SUFFIXES = ("pe", "no", "te", "ta", "an", "p")

    def segment(self, word: str) -> list[str]:
        if len(word) <= 3:
            return [word]
        prefixes: list[str] = []
        suffixes: list[str] = []
        rem = word

        for pref in self.PERSON_CLITICS:
            if rem.startswith(pref) and len(rem) - len(pref) >= 3:
                prefixes.append(pref)
                rem = rem[len(pref) :]
                break

        for suf in self.SUFFIXES:
            if rem.endswith(suf) and len(rem) - len(suf) >= 3:
                suffixes.insert(0, suf)
                rem = rem[: -len(suf)]
                break

        return prefixes + [rem] + suffixes


def _tiktoken_char_boundaries(enc: Any, word: str) -> tuple[int, set[int], int]:
    """Decode tiktoken byte-BPE tokens and map cleanly to character boundaries, counting intra-char UTF-8 splits."""
    tids = enc.encode(word)
    token_bytes = [enc.decode_single_token_bytes(tid) for tid in tids]
    char_end_byte: dict[int, int] = {}
    bpos = 0
    for idx, ch in enumerate(word, start=1):
        bpos += len(ch.encode("utf-8"))
        char_end_byte[bpos] = idx

    total_bytes = bpos
    bounds: set[int] = set()
    intra_char = 0
    cum = 0
    for tb in token_bytes[:-1]:
        cum += len(tb)
        if cum in char_end_byte:
            c_idx = char_end_byte[cum]
            if 0 < c_idx < len(word):
                bounds.add(c_idx)
        elif 0 < cum < total_bytes:
            intra_char += 1
    return len(tids), bounds, intra_char


def _hf_char_boundaries(tok: Any, word: str) -> tuple[int, set[int], int]:
    """Extract character-level internal boundaries via HF `return_offsets_mapping=True`.

    Explicitly excludes:
      - standalone SentencePiece leading metaspace `'▁'` (which mT5 fast tokenizers can emit with offset `(0, 1)`!)
      - zero-width spans `(s == e)`
      - word edges `0` and `len(word)`.
    """
    word_nfc = unicodedata.normalize("NFC", word)
    enc = tok(word_nfc, add_special_tokens=False, return_offsets_mapping=True)
    offsets: list[tuple[int, int]] = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
    tids = enc["input_ids"]
    pieces = tok.convert_ids_to_tokens(tids)

    bounds: set[int] = set()
    for piece, (start, end) in zip(pieces, offsets, strict=True):
        if piece == "▁" or start == end:
            continue
        if 0 < end < len(word_nfc):
            bounds.add(end)
    return len(tids), bounds, 0


# ---------------------------------------------------------------------------
# 3. Bootstrap Statistics (Mean CI, Micro MBA CI, Spearman & Partial Spearman)
# ---------------------------------------------------------------------------
def _bootstrap_mean_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean_val = float(arr.mean())
    if n == 1:
        return {"n": 1, "mean": round(mean_val, 4), "ci95_low": round(mean_val, 4), "ci95_high": round(mean_val, 4)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return {"n": n, "mean": round(mean_val, 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4)}


def _bootstrap_mba_ci(
    tp_list: list[int], fp_list: list[int], fn_list: list[int], n_boot: int = 2000, seed: int = 42
) -> dict[str, Any]:
    tp = np.asarray(tp_list, dtype=np.float64)
    fp = np.asarray(fp_list, dtype=np.float64)
    fn = np.asarray(fn_list, dtype=np.float64)
    n = len(tp)

    stp, sfp, sfn = float(tp.sum()), float(fp.sum()), float(fn.sum())
    p = stp / (stp + sfp) if (stp + sfp) > 0 else 0.0
    r = stp / (stp + sfn) if (stp + sfn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    btp, bfp, bfn = tp[idx].sum(axis=1), fp[idx].sum(axis=1), fn[idx].sum(axis=1)
    bp = np.divide(btp, btp + bfp, out=np.zeros_like(btp), where=(btp + bfp) > 0)
    br = np.divide(btp, btp + bfn, out=np.zeros_like(btp), where=(btp + bfn) > 0)
    bf1 = np.divide(2 * bp * br, bp + br, out=np.zeros_like(bp), where=(bp + br) > 0)

    p_lo, p_hi = np.percentile(bp, [2.5, 97.5])
    r_lo, r_hi = np.percentile(br, [2.5, 97.5])
    f1_lo, f1_hi = np.percentile(bf1, [2.5, 97.5])

    return {
        "precision": round(p, 4),
        "precision_ci95": [round(float(p_lo), 4), round(float(p_hi), 4)],
        "recall": round(r, 4),
        "recall_ci95": [round(float(r_lo), 4), round(float(r_hi), 4)],
        "f1": round(f1, 4),
        "f1_ci95": [round(float(f1_lo), 4), round(float(f1_hi), 4)],
        "total_tp": int(stp),
        "total_fp": int(sfp),
        "total_fn": int(sfn),
    }


def _bootstrap_spearman_ci(x: list[float], y: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = len(xa)
    res = spearmanr(xa, ya)
    rho = 0.0 if math.isnan(float(res.statistic)) else float(res.statistic)
    pval = 1.0 if math.isnan(float(res.pvalue)) else float(res.pvalue)

    rng = np.random.default_rng(seed)
    boot_rhos: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = float(spearmanr(xa[idx], ya[idx]).statistic)
        if not math.isnan(r):
            boot_rhos.append(r)
    lo, hi = np.percentile(boot_rhos, [2.5, 97.5]) if boot_rhos else (0.0, 0.0)
    return {
        "rho": round(rho, 4),
        "p_value": float(f"{pval:.3e}"),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
    }


def _partial_spearman_value(xa: np.ndarray, ya: np.ndarray, za: np.ndarray) -> float:
    rx, ry, rz = rankdata(xa), rankdata(ya), rankdata(za)
    rxy = float(np.corrcoef(rx, ry)[0, 1])
    rxz = float(np.corrcoef(rx, rz)[0, 1])
    ryz = float(np.corrcoef(ry, rz)[0, 1])
    denom = math.sqrt(max(1e-12, (1.0 - rxz * rxz) * (1.0 - ryz * ryz)))
    return max(-1.0, min(1.0, (rxy - rxz * ryz) / denom))


def _bootstrap_partial_spearman_ci(
    x: list[float], y: list[float], z: list[float], n_boot: int = 2000, seed: int = 42
) -> dict[str, Any]:
    xa, ya, za = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), np.asarray(z, dtype=np.float64)
    n = len(xa)
    rho_p = _partial_spearman_value(xa, ya, za)
    df = max(1, n - 3)
    t_stat = rho_p * math.sqrt(df / max(1e-12, 1.0 - rho_p * rho_p))
    pval = float(2.0 * (1.0 - student_t.cdf(abs(t_stat), df)))

    rng = np.random.default_rng(seed)
    boot_rhos: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = _partial_spearman_value(xa[idx], ya[idx], za[idx])
        if not math.isnan(r):
            boot_rhos.append(r)
    lo, hi = np.percentile(boot_rhos, [2.5, 97.5]) if boot_rhos else (0.0, 0.0)
    return {
        "partial_rho": round(rho_p, 4),
        "p_value": float(f"{pval:.3e}"),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
    }


def _matched_random_baseline(
    locked: list[dict[str, Any]], pred_bounds_list: list[set[int]], n_mc: int = 300, seed: int = 42
) -> dict[str, Any]:
    rng = random.Random(seed)
    f1s: list[float] = []
    for _ in range(n_mc):
        tp = fp = fn = 0
        for item, pb in zip(locked, pred_bounds_list, strict=True):
            wlen = len(item["word"])
            k = len(pb)
            gb = item["gold_boundaries"]
            if wlen <= 1 or k == 0:
                rb: set[int] = set()
            else:
                rb = set(rng.sample(range(1, wlen), min(k, wlen - 1)))
            tp += len(gb & rb)
            fp += len(rb - gb)
            fn += len(gb - rb)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)
    lo, hi = np.percentile(f1s, [2.5, 97.5])
    return {
        "n_monte_carlo": n_mc,
        "f1_mean": round(float(np.mean(f1s)), 4),
        "f1_ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def _evaluate_tokenizer(
    name: str,
    items: list[dict[str, Any]],
    outputs: list[tuple[int, set[int], int]],
    n_boot: int,
    n_mc: int,
    seed: int,
) -> dict[str, Any]:
    fert_list: list[float] = []
    tpc_list: list[float] = []
    pred_bounds_list: list[set[int]] = []
    tp_list: list[int] = []
    fp_list: list[int] = []
    fn_list: list[int] = []
    clitic_hits = clitic_total = affix_hits = affix_total = 0
    intra_splits_total = intra_words = 0

    for item, (n_toks, pb, intra) in zip(items, outputs, strict=True):
        gb = item["gold_boundaries"]
        cb = item["clitic_boundaries"]
        ab = item["affix_boundaries"]
        fert_list.append(float(n_toks))
        tpc_list.append(n_toks / max(1, len(item["word"])))
        pred_bounds_list.append(pb)
        tp_list.append(len(gb & pb))
        fp_list.append(len(pb - gb))
        fn_list.append(len(gb - pb))
        clitic_hits += len(cb & pb)
        clitic_total += len(cb)
        affix_hits += len(ab & pb)
        affix_total += len(ab)
        if intra > 0:
            intra_splits_total += intra
            intra_words += 1

    mba = _bootstrap_mba_ci(tp_list, fp_list, fn_list, n_boot=n_boot, seed=seed)
    morph_counts = [float(x["n_morphemes"]) for x in items]
    char_lens = [float(len(x["word"])) for x in items]
    spearman = _bootstrap_spearman_ci(fert_list, morph_counts, n_boot=n_boot, seed=seed)
    partial_spearman = _bootstrap_partial_spearman_ci(fert_list, morph_counts, char_lens, n_boot=n_boot, seed=seed)
    rand_base = _matched_random_baseline(items, pred_bounds_list, n_mc=n_mc, seed=seed)

    return {
        "tokenizer": name,
        "n_evaluated": len(items),
        "fertility": _bootstrap_mean_ci(fert_list, n_boot=n_boot, seed=seed),
        "tokens_per_char": _bootstrap_mean_ci(tpc_list, n_boot=n_boot, seed=seed),
        "intra_char_utf8_splits": {"total_splits": intra_splits_total, "words_affected": intra_words},
        "mba": mba,
        "boundary_type_recall": {
            "clitic_eq_recall": round(clitic_hits / max(1, clitic_total), 4),
            "clitic_eq_hits": clitic_hits,
            "clitic_eq_total": clitic_total,
            "affix_hyphen_recall": round(affix_hits / max(1, affix_total), 4),
            "affix_hyphen_hits": affix_hits,
            "affix_hyphen_total": affix_total,
        },
        "spearman_tokens_vs_morphemes": spearman,
        "partial_spearman_ctrl_char_len": partial_spearman,
        "random_baseline_matched_k": rand_base,
        "delta_f1_over_random": round(mba["f1"] - rand_base["f1_mean"], 4),
    }


def _resolve_doc_split_for_locked(
    locked: list[dict[str, Any]],
    splits_path: Path | None = SPLITS_JSON,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    """Split locked words strictly by doc_id (zero doc overlap) using saved splits or deterministic fallback."""
    train_doc_ids: set[str] = set()
    test_doc_ids: set[str] = set()

    if splits_path and splits_path.exists():
        sp = json.loads(splits_path.read_text(encoding="utf-8"))
        for dinfo in sp.get("dialects", {}).values():
            train_doc_ids.update(dinfo.get("train_doc_ids", []))
            test_doc_ids.update(dinfo.get("test_doc_ids", []))

    locked_docs = sorted({x["doc_id"] for x in locked})
    if not (train_doc_ids and test_doc_ids and set(locked_docs).issubset(train_doc_ids | test_doc_ids)):
        rng = random.Random(seed)
        docs_shuf = list(locked_docs)
        rng.shuffle(docs_shuf)
        n_test = max(1, round(len(docs_shuf) * 0.34))
        if n_test >= len(docs_shuf):
            n_test = max(1, len(docs_shuf) - 1)
        test_doc_ids = set(docs_shuf[:n_test])
        train_doc_ids = set(docs_shuf[n_test:])

    assert train_doc_ids.isdisjoint(test_doc_ids), "Document leakage detected between BPE train and test!"

    train_items = [x for x in locked if x["doc_id"] in train_doc_ids]
    test_items = [x for x in locked if x["doc_id"] in test_doc_ids]
    return train_items, test_items, sorted(train_doc_ids), sorted(test_doc_ids)


def run_probe(
    csv_path: Path = DB_CSV,
    splits_path: Path | None = SPLITS_JSON,
    out_path: Path = OUT_JSON,
    n_boot: int = 2000,
    n_mc: int = 300,
    seed: int = 42,
    include_llm: bool = False,
) -> dict[str, Any]:
    """Run the Ainu tokenization probe with zero-leakage BPE sweep and 5-tokenizer LLM suite."""
    locked, audit = audit_and_lock_words(csv_path=csv_path)
    words = [x["word"] for x in locked]

    # 1. Zero-shot LLM tokenizers (5 Disentangle Lab tokenizers, evaluated on all locked forms)
    zero_shot_llm: dict[str, Any] = {}
    if include_llm:
        import tiktoken  # type: ignore[import-not-found]
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        for enc_name in ("o200k_base", "cl100k_base"):
            enc = tiktoken.get_encoding(enc_name)
            outs = [_tiktoken_char_boundaries(enc, w) for w in words]
            zero_shot_llm[enc_name] = _evaluate_tokenizer(enc_name, locked, outs, n_boot=n_boot, n_mc=n_mc, seed=seed)

        for hf_name in ("xlm-roberta-base", "google/mt5-base", "Llamacha/pos_quechua"):
            tok = AutoTokenizer.from_pretrained(hf_name, use_fast=True)
            outs = [_hf_char_boundaries(tok, w) for w in words]
            zero_shot_llm[hf_name] = _evaluate_tokenizer(hf_name, locked, outs, n_boot=n_boot, n_mc=n_mc, seed=seed)

    # 2. Leak-free document-held-out BPE sweep (V in {64, 128, 256, 512})
    # Also exclude exact text_norm types seen in train so dictionary repetitions cannot leak into test!
    train_items, raw_test_items, train_docs, test_docs = _resolve_doc_split_for_locked(
        locked, splits_path=splits_path, seed=seed
    )
    train_words = [x["word"] for x in train_items]
    train_word_set = set(train_words)
    overlap_test_count = sum(1 for x in raw_test_items if x["word"] in train_word_set)
    test_items = [x for x in raw_test_items if x["word"] not in train_word_set]
    test_words = [x["word"] for x in test_items]

    assert set(train_words).isdisjoint(set(test_words)), "Exact text_norm overlap in BPE held-out test!"

    bpe_models: dict[str, Any] = {}
    for vs in (64, 128, 256, 512):
        bpe = SimpleBPE(vocab_size=vs)
        bpe.train(train_words)
        bpe_outs = [(len(pcs := bpe.encode(w)), _boundaries_from_pieces(pcs), 0) for w in test_words]
        bpe_models[f"bpe_{vs}"] = _evaluate_tokenizer(
            f"bpe_{vs}", test_items, bpe_outs, n_boot=n_boot, n_mc=n_mc, seed=seed
        )

    # Character baseline on full locked & on held-out test for clean reference
    char_full = [(len(w), set(range(1, len(w))), 0) for w in words]
    char_test = [(len(w), set(range(1, len(w))), 0) for w in test_words]

    # 3. Reference upper bound / oracle (EXPLICITLY separated & flagged as circular on '=')
    oracle = AinuRuleCliticOracle()
    oracle_outs = [(len(pcs := oracle.segment(w)), _boundaries_from_pieces(pcs), 0) for w in words]
    oracle_res = _evaluate_tokenizer("ainu_rule_clitic_oracle", locked, oracle_outs, n_boot=n_boot, n_mc=n_mc, seed=seed)
    oracle_res["circularity_warning"] = (
        "CIRCULAR UPPER BOUND ON '=' CLITICS: Matches Ainu person-clitic prefixes used to construct "
        "partial gold '=' boundaries. Do NOT compare directly against zero-shot LLM or statistical BPE tokenizers "
        "(note low affix '-' recall)."
    )

    payload = {
        "probe_version": "0.2.0",
        "unicode_normalization": "NFC",
        "sentencepiece_leading_metaspace_excluded": True,
        "bootstrap_resamples": n_boot,
        "random_baseline_draws": n_mc,
        "seed": seed,
        "audit": audit,
        "zero_shot_llm_tokenizers": zero_shot_llm,
        "document_heldout_bpe": {
            "protocol": "train_on_train_docs_eval_on_unseen_heldout_test_docs",
            "zero_doc_overlap": set(train_docs).isdisjoint(set(test_docs)),
            "zero_exact_text_norm_overlap": set(train_words).isdisjoint(set(test_words)),
            "train_doc_ids": train_docs,
            "test_doc_ids": test_docs,
            "n_train_words": len(train_items),
            "n_raw_heldout_test_words": len(raw_test_items),
            "exact_overlap_dropped_from_test": overlap_test_count,
            "n_test_words": len(test_items),
            "char_heldout_ref": _evaluate_tokenizer("char", test_items, char_test, n_boot=n_boot, n_mc=n_mc, seed=seed),
            "models": bpe_models,
        },
        "reference_upper_bounds": {
            "char_full": _evaluate_tokenizer("char", locked, char_full, n_boot=n_boot, n_mc=n_mc, seed=seed),
            "ainu_rule_clitic_oracle": oracle_res,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _print_row(label: str, m: dict[str, Any]) -> None:
    print(
        f"  {label:<24s} | Fert={m['fertility']['mean']:.3f} [{m['fertility']['ci95_low']:.3f},{m['fertility']['ci95_high']:.3f}] "
        f"| TPC={m['tokens_per_char']['mean']:.3f} "
        f"| MBA-F1={m['mba']['f1']:.4f} [{m['mba']['f1_ci95'][0]:.4f},{m['mba']['f1_ci95'][1]:.4f}] "
        f"| Clitic(=)R={m['boundary_type_recall']['clitic_eq_recall']:.3f} "
        f"| Affix(-)R={m['boundary_type_recall']['affix_hyphen_recall']:.3f} "
        f"| rho_p={m['partial_spearman_ctrl_char_len']['partial_rho']:+.3f} "
        f"| ΔRand={m['delta_f1_over_random']:+.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ainu morphological tokenization probe (v0.2.0).")
    parser.add_argument("--include-llm", action="store_true", help="Run all 5 Disentangle Lab zero-shot LLM tokenizers.")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    res = run_probe(n_boot=args.n_boot, include_llm=args.include_llm)

    print(f"=== 1. ZERO-SHOT 5-TOKENIZER PROBE (locked n={res['audit']['locked_unique_dialect_forms']}) ===")
    if res["zero_shot_llm_tokenizers"]:
        for name in LLM_TOKENIZER_ORDER:
            if name in res["zero_shot_llm_tokenizers"]:
                _print_row(name, res["zero_shot_llm_tokenizers"][name])
    else:
        print("  (Run with --include-llm to evaluate the 5 Disentangle Lab tokenizers)")

    bpe = res["document_heldout_bpe"]
    print(f"\n=== 2. DOCUMENT-HELD-OUT BPE SWEEP (train n={bpe['n_train_words']} -> held-out test n={bpe['n_test_words']}, zero doc overlap={bpe['zero_doc_overlap']}) ===")
    _print_row("char (held-out ref)", bpe["char_heldout_ref"])
    for name, m in bpe["models"].items():
        _print_row(name, m)

    print("\n=== 3. REFERENCE UPPER BOUNDS (NOT comparable tokenizers) ===")
    _print_row("char (full locked)", res["reference_upper_bounds"]["char_full"])
    _print_row("clitic_oracle [CIRCULAR]", res["reference_upper_bounds"]["ainu_rule_clitic_oracle"])


if __name__ == "__main__":
    main()
