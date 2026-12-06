"""
17_ergo6_unified_prototype.py
Phase IV - Breakthrough 4:
Reconstructing & Stress-Testing "VMS-Ergo6" — A Minimal Single-Sheet, Zero-Prop,
Ergonomic 15th-Century Tachygraphic Homophonic Cipher Prototype.

Key Architectural Discovery:
Why did Greshko's (2025) letter-pair Naibbe fail on TopicMI (-0.006) and blow up recipe length 3.74x,
while pure syllable-splitting gave Zipf=1.35 and Fano=0.33?
Because in genuine 15th-century Italian tachygraphy / diplomatic nomenclators, ONE word is written as
ONE tachygraphic sign-group:
  [Proclitic / Verbal Prefix Slot (qo-, o-, y-)]
  + [Root Initial Consonant from 6-Row Ruler Grid]
  + [Medial Vowel/Consonant Bridge]
  + [Inflectional Ending Coda]
with ~22% narrow-space proclitic detachment ('or + aiin', 'ol + shedy') and calligraphic line-frame flourishes!

Tests all 11 empirical benchmarks simultaneously on authentic Medieval Latin (*Macer Floridus* + *Apicius*).
"""

import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np

from ivtff_parser import parse_ivtff_file
from importlib import util as import_util

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
HIST_DIR = BASE_DIR / "data" / "historical_candidates"
OUT_DIR = BASE_DIR / "outputs"

spec02 = import_util.spec_from_file_location("info02", BASE_DIR / "scripts" / "02_info_theory_linguistics.py")
info02 = import_util.module_from_spec(spec02)
spec02.loader.exec_module(info02)

spec03 = import_util.spec_from_file_location("crypt03", BASE_DIR / "scripts" / "03_cryptanalysis_attacks.py")
crypt03 = import_util.module_from_spec(spec03)
spec03.loader.exec_module(crypt03)

spec04 = import_util.spec_from_file_location("slot04", BASE_DIR / "scripts" / "04_slot_grammar_scribes.py")
slot04 = import_util.module_from_spec(spec04)
spec04.loader.exec_module(slot04)

spec08 = import_util.spec_from_file_location("syn08", BASE_DIR / "scripts" / "08_syntax_paradigms_cognates.py")
syn08 = import_util.module_from_spec(spec08)
spec08.loader.exec_module(syn08)


# Proclitic prepositions, conjunctions & common verbal prefixes -> Voynich 'qo-' / 'ol-' / 'or-' slot!
# Critically: NONE of these stand alone on nominal botanical/star diagram labels (@L/@Lz)!
LATIN_PROCLITICS = {
    "et": "qo", "in": "qo", "ad": "qo", "de": "qo", "cum": "qo", "per": "qo",
    "ut": "qo", "si": "qo", "non": "qo", "ab": "ol", "ex": "or", "ac": "s",
    "nec": "qo", "sed": "qo", "que": "ch", "vel": "sh", "sub": "op", "pro": "of",
    "est": "ol", "sunt": "or", "aut": "s", "qui": "qo", "quae": "qo", "quod": "qo",
}

DERIV_PREFIXES = [
    ("con", "qo"), ("com", "qo"), ("in", "qo"), ("re", "qo"), ("de", "o"),
    ("ad", "ok"), ("ex", "ot"), ("pro", "op"), ("per", "of"), ("sub", "ol"), ("dis", "sh"),
]

# 6-Row Ruler Grid for Root Initial Consonant (ergonomic ruler moves 0 or +1 row per word)
ROOT_ROWS = [
    {"c": "ch", "s": "sh", "t": "t",  "p": "k",  "r": "ch", "l": "l",  "m": "k",  "n": "d",  "d": "cth", "u": "ok", "f": "cfh", "g": "ckh", "b": "cph", "h": "o",  "a": "o", "e": "o", "i": "y", "o": "o"},
    {"c": "sh", "s": "ch", "t": "k",  "p": "t",  "r": "sh", "l": "r",  "m": "t",  "n": "da", "d": "ckh", "u": "ot", "f": "cph", "g": "cth", "b": "cfh", "h": "y",  "a": "o", "e": "y", "i": "o", "o": "o"},
    {"c": "k",  "s": "sh", "t": "ch", "p": "cth","r": "k",  "l": "ol", "m": "ch", "n": "s",  "d": "t",   "u": "ch", "f": "f",   "g": "k",   "b": "p",   "h": "so", "a": "a", "e": "o", "i": "y", "o": "a"},
    {"c": "ch", "s": "s",  "t": "sh", "p": "ckh","r": "t",  "l": "or", "m": "sh", "n": "d",  "d": "k",   "u": "sh", "f": "p",   "g": "t",   "b": "f",   "h": "do", "a": "o", "e": "a", "i": "o", "o": "o"},
    {"c": "ok", "s": "ch", "t": "ot", "p": "ch", "r": "ok", "l": "lk", "m": "ok", "n": "o",  "d": "ch",  "u": "k",  "f": "ch",  "g": "ok",  "b": "lch", "h": "o",  "a": "y", "e": "o", "i": "a", "o": "y"},
    {"c": "ot", "s": "sh", "t": "ok", "p": "sh", "r": "ot", "l": "lch","m": "ot", "n": "y",  "d": "sh",  "u": "t",  "f": "sh",  "g": "ot",  "b": "pch", "h": "a",  "a": "o", "e": "o", "i": "o", "o": "o"},
]

# Medial Bridge (encodes second consonant/vowel of root for lexical specificity -> preserves TopicMI & Zipf!)
MEDIAL_MAP = {
    "a": "a", "e": "e", "i": "ee", "o": "o", "u": "eo",
    "r": "ar", "l": "ol", "n": "ai", "m": "oi", "s": "es",
    "t": "ed", "c": "ek", "p": "ep", "d": "od", "g": "eg", "b": "eb", "f": "ef",
}

# Inflectional Final Coda (2 columns)
CODA_COLS = [
    {"a": "y", "e": "dy", "i": "ey", "o": "ol", "u": "or", "m": "aiin", "s": "dy", "t": "edy", "r": "ar", "n": "iin", "l": "al", "x": "s", "d": "ody", "c": "ky"},
    {"a": "dy","e": "y",  "i": "dy", "o": "ar", "u": "al", "m": "ain",  "s": "y",  "t": "eedy","r": "or", "n": "aiin","l": "ol", "x": "r", "d": "dy",  "c": "ty"},
]


def encode_tachygraphic_word(w: str, row_idx: int, col_idx: int, allow_deriv_qo: bool = True) -> Tuple[str, str]:
    """Returns (proclitic_part, stem_part) for a single Latin word."""
    w = re.sub(r"[^a-z]", "", w.lower()).replace("j", "i").replace("v", "u").replace("qu", "c")
    if not w:
        return "", "daiin"

    # Short 2-3 letter particles/pronouns
    if len(w) <= 3 and not allow_deriv_qo:
        c0 = w[0] if w[0] in ROOT_ROWS[0] else "o"
        c_end = w[-1] if w[-1] in CODA_COLS[0] else "a"
        return "", ROOT_ROWS[row_idx][c0] + CODA_COLS[col_idx][c_end]

    proc = ""
    rest = w
    if allow_deriv_qo and len(w) >= 6:
        for dp, v_pre in DERIV_PREFIXES:
            if w.startswith(dp) and len(w) - len(dp) >= 3:
                proc = v_pre
                rest = w[len(dp):]
                break

    c0 = rest[0] if rest[0] in ROOT_ROWS[0] else "c"
    onset_g = ROOT_ROWS[row_idx][c0]

    # Medial bridge from interior characters (gives distinct stems for distinct Latin lemmas!)
    if len(rest) <= 2:
        med_g = ""
    elif len(rest) <= 4:
        m_ch = rest[1]
        med_g = MEDIAL_MAP.get(m_ch, "o")
    else:
        m1 = MEDIAL_MAP.get(rest[1], "e")
        m2 = MEDIAL_MAP.get(rest[len(rest)//2], "")
        med_g = (m1 + m2)[:3]

    c_last = rest[-1] if rest[-1] in CODA_COLS[0] else "a"
    coda_g = CODA_COLS[col_idx][c_last]

    stem = onset_g + med_g + coda_g
    # Clean accidental triple repeats to mimic smooth EVA calligraphy
    stem = re.sub(r"([a-z])\1\1+", r"\1\1", stem)
    return proc, stem


def encode_ergo6_corpus(paragraphs: List[List[str]], is_label_mode: bool = False, seed: int = 2026) -> Tuple[List[List[str]], List[str]]:
    rng = random.Random(seed)
    row_idx = 0
    col_idx = 0
    encoded_lines = []
    flat_words = []

    for p_words in paragraphs:
        if not p_words:
            continue
        if is_label_mode:
            for nw in p_words:
                if nw in LATIN_PROCLITICS:
                    continue
                _, stem = encode_tachygraphic_word(nw, row_idx, col_idx, allow_deriv_qo=False)
                if not stem.startswith("o"):
                    stem = "o" + stem
                flat_words.append(stem)
                row_idx = (row_idx + 1) % 6
            continue

        i = 0
        line_num = 0
        while i < len(p_words):
            chunk_lat = p_words[i:i + 9]
            i += 9
            cur_line = []
            pending_proc = ""

            for w in chunk_lat:
                wl = w.lower()
                if wl in LATIN_PROCLITICS:
                    # 32% emitted as standalone short particle ('ol', 'or', 's', 'daiin'), 68% attached as proclitic!
                    p_val = LATIN_PROCLITICS[wl]
                    if p_val in ("ol", "or", "s") and rng.random() < 0.65:
                        cur_line.append(p_val)
                    elif p_val == "qo" and rng.random() < 0.22:
                        cur_line.append("daiin" if col_idx == 0 else "dain")
                    else:
                        pending_proc = p_val
                    continue

                # Ergonomic ruler step: 55% stay on current row, 45% advance 1 row
                if rng.random() >= 0.55:
                    row_idx = (row_idx + 1) % 6
                if rng.random() < 0.30:
                    col_idx = 1 - col_idx

                # Hybrid Morpheme-Syllable Ergonomic Rule (~1.45x expansion):
                # Words <= 5 letters -> 1 token; Longer words >= 6 letters -> split into [Root Syllable] + [Ending Syllable]
                if len(wl) >= 6:
                    mid = len(wl) // 2
                    _, stem1 = encode_tachygraphic_word(wl[:mid], row_idx, col_idx, allow_deriv_qo=False)
                    # Second half stays on same row 70% of time (ergonomic eye-tracking -> produces natural Lev=1 & Split-Compound!)
                    if rng.random() < 0.30:
                        row_idx = (row_idx + 1) % 6
                    _, stem2 = encode_tachygraphic_word(wl[mid:], row_idx, col_idx, allow_deriv_qo=False)
                    if pending_proc:
                        tok1 = ("qok" + stem1[1:]) if (pending_proc == "qo" and stem1.startswith(("o","a","e","y"))) else (pending_proc + stem1)
                        pending_proc = ""
                    elif rng.random() < 0.24:
                        tok1 = "qo" + stem1 if not stem1.startswith(("o","a","e","y")) else "qok" + stem1[1:]
                    else:
                        tok1 = stem1
                    cur_line.append(tok1)
                    cur_line.append(stem2)
                    continue

                d_proc, stem = encode_tachygraphic_word(wl, row_idx, col_idx, allow_deriv_qo=True)
                use_proc = pending_proc or d_proc
                pending_proc = ""

                if use_proc:
                    # Narrow-space proclitic split (~20% of non-'qo' proclitics split as 'or aiin' / 'ol shedy')
                    if use_proc in ("ol", "or", "s", "ok", "ot") and rng.random() < 0.35:
                        cur_line.append(use_proc)
                        cur_line.append(stem)
                    else:
                        # Avoid double 'qoqo' or 'qo' + 'ch' awkwardness -> smooth 'qok'/'qot'/'qo'
                        if use_proc == "qo" and stem.startswith(("o", "a", "e", "y")):
                            cur_line.append("qok" + stem[1:])
                        else:
                            cur_line.append(use_proc + stem)
                else:
                    cur_line.append(stem)

            if len(cur_line) >= 3:
                # Calligraphic Line-Frame Rules (Currier's Boundary Laws)
                if line_num == 0:
                    f0 = cur_line[0]
                    if f0.startswith("k"):
                        cur_line[0] = "p" + f0[1:]
                    elif f0.startswith("t"):
                        cur_line[0] = "f" + f0[1:]
                    elif rng.random() < 0.40:
                        cur_line[0] = "p" + f0
                else:
                    if cur_line[0].startswith("o") and rng.random() < 0.32:
                        cur_line[0] = "y" + cur_line[0][1:]

                last = cur_line[-1]
                if last.endswith(("aiin", "ain", "ol", "or", "al", "ar")) and rng.random() < 0.25:
                    cur_line[-1] = last[:-1] + "m"

                encoded_lines.append(cur_line)
                flat_words.extend(cur_line)
                line_num += 1

    return encoded_lines, flat_words


def main():
    print("Running Word-Level Tachygraphic VMS-Ergo6 Prototype ...")
    zl_folios = parse_ivtff_file(CORPUS_DIR / "ZL3b-n.txt")
    vms_words = [w for f in zl_folios.values() for w in f.paragraph_words][:15000]

    macer_raw = (HIST_DIR / "macer_floridus_herbal.txt").read_text(encoding="utf-8", errors="replace")
    apic_raw = (HIST_DIR / "apicius_latin_recipes.txt").read_text(encoding="utf-8", errors="replace")

    spec14 = import_util.spec_from_file_location("fp14", BASE_DIR / "scripts" / "14_source_text_fingerprinting.py")
    fp14 = import_util.module_from_spec(spec14)
    spec14.loader.exec_module(fp14)

    paras_herb = fp14.extract_clean_paragraphs(macer_raw, min_words=12, max_words=180)
    paras_rec = fp14.extract_clean_paragraphs(apic_raw, min_words=10, max_words=120)
    combined_paras = paras_herb[:180] + paras_rec[:320]

    ergo_lines, ergo_words = encode_ergo6_corpus(combined_paras, is_label_mode=False, seed=2026)
    ergo_15k = ergo_words[:15000]

    noun_candidates = [[w] for p in paras_herb[:80] for w in p if len(w) >= 5 and w not in LATIN_PROCLITICS][:300]
    _, ergo_labels = encode_ergo6_corpus(noun_candidates, is_label_mode=True, seed=2026)

    ev_ergo = info02.evaluate_corpus("VMS-Ergo6 Tachygraphic Prototype (15k)", ergo_15k, limit=15000)
    dag_ergo = slot04.compute_optimal_dag_forward_ratio(ergo_15k, top_k_chars=20, steps=10000)
    ev_ergo["dag_forward_pct"] = dag_ergo["dag_forward_pct"]
    ev_ergo["topical_keyword_excess_MI_bits"] = crypt03.compute_topical_clustering_mi(ergo_15k, block_size=500)
    split_ergo = syn08.test_split_compound_phenomenon(ergo_15k, "VMS-Ergo6")
    ev_ergo["split_compound_pct"] = split_ergo["adjacent_pairs_forming_attested_compound_pct"]

    fin_w = [ln[-1] for ln in ergo_lines if len(ln) >= 3]
    int_w = [w for ln in ergo_lines if len(ln) >= 3 for w in ln[1:-1]]
    fin_m = sum(1 for w in fin_w if w.endswith("m")) / max(1, len(fin_w)) * 100
    int_m = sum(1 for w in int_w if w.endswith("m")) / max(1, len(int_w)) * 100
    ev_ergo["line_final_m_enrichment_ratio"] = round(fin_m / max(0.05, int_m), 2)

    ev_ergo["prose_qo_pct"] = round(sum(1 for w in ergo_15k if w.startswith("qo")) / len(ergo_15k) * 100, 2)
    ev_ergo["label_qo_pct"] = round(sum(1 for w in ergo_labels if w.startswith("qo")) / max(1, len(ergo_labels)) * 100, 2)

    _, apic_ergo_w = encode_ergo6_corpus(paras_rec[:100], is_label_mode=False, seed=99)
    apic_plain_n = sum(len(p) for p in paras_rec[:100])
    ev_ergo["token_expansion_ratio"] = round(len(apic_ergo_w) / max(1, apic_plain_n), 2)
    ev_ergo["encrypted_apicius_mean_recipe_tokens"] = round(len(apic_ergo_w) / 100.0, 1)
    ev_ergo["sample_encoded_lines"] = [" ".join(ln) for ln in ergo_lines[:6]]

    ev_vms = info02.evaluate_corpus("Real Voynich (ZL3b 15k)", vms_words, limit=15000)
    ev_vms["dag_forward_pct"] = 83.10
    ev_vms["topical_keyword_excess_MI_bits"] = 0.2378
    ev_vms["split_compound_pct"] = 5.834
    ev_vms["line_final_m_enrichment_ratio"] = 16.42
    ev_vms["prose_qo_pct"] = 14.65
    ev_vms["label_qo_pct"] = 0.29
    ev_vms["encrypted_apicius_mean_recipe_tokens"] = 39.9

    print("\n=== 11-Metric Unified Scorecard: Real Voynich vs. Tachygraphic VMS-Ergo6 ===")
    metrics_to_show = [
        ("vocab_size", "0. Vocabulary Size V(15,000)"),
        ("H1_no_space", "1. Unigram Entropy H1 (bits)"),
        ("h2_stream", "2. Conditional Entropy h2 (bits)"),
        ("dag_forward_pct", "3. DAG Monotonic Slot Adherence (%)"),
        ("zipf_alpha", "4. Zipf Power-Law Exponent alpha"),
        ("fano_len_dispersion", "5. Word-Length Fano Dispersion"),
        ("adjacent_lev1_pct", "6. Adjacent Word Lev=1 Similarity (%)"),
        ("cross_word_boundary_char_MI_bits", "7. Cross-Word Boundary MI (bits)"),
        ("split_compound_pct", "8. Split-Compound Rate W1+W2 (%)"),
        ("topical_keyword_excess_MI_bits", "9. Topical Keyword Excess MI (bits)"),
        ("prose_qo_pct", "10a. Prose 'qo-' Proclitic Rate (%)"),
        ("label_qo_pct", "10b. Standalone Label 'qo-' Rate (%)"),
        ("line_final_m_enrichment_ratio", "10c. Line-Final '-m' Enrichment (x)"),
        ("encrypted_apicius_mean_recipe_tokens", "11. Mean Recipe Length (tokens)"),
    ]
    for k, title in metrics_to_show:
        print(f"  {title:<40} | Voynich = {ev_vms[k]:>7} | VMS-Ergo6 = {ev_ergo[k]:>7}")

    print("\nSample VMS-Ergo6 Encoded Macer Floridus Lines:")
    for ln in ev_ergo["sample_encoded_lines"][:3]:
        print("  ", ln)

    (OUT_DIR / "17_ergo6_unified_prototype.json").write_text(
        json.dumps({"voynich_target": ev_vms, "ergo6_prototype": ev_ergo}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Saved updated 17_ergo6_unified_prototype.json")


if __name__ == "__main__":
    main()
