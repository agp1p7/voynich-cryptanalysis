"""
07_east_asian_syllable_test.py
Phase II - Test B:
Empirical Test of the East Asian / Sinitic Tonal-Syllable Slot Hypothesis
(proposed conceptually by Jorge Stolfi, Zandbergen, and tonal-script researchers).

Acquires genuine Classical Chinese medical & herbal pharmacopoeia texts from Project Gutenberg:
- Shennong Bencaojing / Bencao Gangmu / Huangdi Neijing (Classical Chinese medical/herbal corpus)
Converts the Classical Chinese characters into alphabetic romanizations under 3 structural encodings:
1. Monosyllabic Toneless Pinyin (e.g., 'huang', 'qi', 'gan', 'cao')
2. Monosyllabic Alphabetic-Tone Pinyin (tones 1..4 encoded as letter suffixes '-y, -r, -l, -d'
   analogous to Hmong RPA / Gwoyeu Romatzyh / Stolfi's tonal coda hypothesis)
3. Lexical Compound (1-to-2 character medical/botanical words with alphabetic tone codas)

Evaluates all 3 encodings against Real Voynich (ZL3b) on:
- Vocabulary size V(15,000) & Heaps' Law beta (testing the "Syllable Inventory Ceiling" bottleneck!)
- Conditional character entropy h2 & Unigram H1
- Optimal DAG Monotonic Forward-Transition Ratio (%)
- Zipf's Law alpha, Word-length Fano dispersion, Lev=1%, Immediate Reduplication Rep% (e.g. 草草/常常),
  Cross-word X-MI, and Topical Keyword Excess MI!
"""

import json
import math
import random
import re
import requests
from collections import Counter
from pathlib import Path
from typing import List, Dict

import numpy as np
from pypinyin import pinyin, Style

from ivtff_parser import parse_ivtff_file
from importlib import util as import_util

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
REF_DIR = BASE_DIR / "data" / "reference_langs"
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


def acquire_classical_chinese_medical_corpus() -> str:
    dest = REF_DIR / "chinese_medical_herbal.txt"
    if dest.exists() and dest.stat().st_size > 40000:
        return dest.read_text(encoding="utf-8", errors="replace")

    # Candidate Gutenberg IDs for Classical Chinese Medical / Herbal / Natural Philosophy texts:
    # pg23950 = 黃帝內經素問 (Huangdi Neijing Suwen - Classical Chinese Medicine!)
    # pg25246 = 本草綱目 (Bencao Gangmu - Chinese Herbal Pharmacopoeia!)
    # pg23873 = 神農本草經 (Shennong Bencaojing - Classic Herbal!)
    urls = [
        "https://www.gutenberg.org/cache/epub/23950/pg23950.txt",
        "https://www.gutenberg.org/cache/epub/23873/pg23873.txt",
        "https://www.gutenberg.org/cache/epub/25246/pg25246.txt",
    ]
    combined = []
    for u in urls:
        try:
            r = requests.get(u, timeout=35)
            if r.status_code == 200 and len(r.text) > 10000:
                body = info02.strip_gutenberg_boilerplate(r.text)
                combined.append(body)
                print(f"[OK] Downloaded Chinese medical/herbal source {u} ({len(body):,} chars)")
                if sum(len(x) for x in combined) > 120000:
                    break
        except Exception as e:
            print(f"[WARN] {u}: {e}")

    full_txt = "\n".join(combined)
    dest.write_text(full_txt, encoding="utf-8")
    return full_txt


TONE_SUFFIX_MAP = {
    "1": "y",
    "2": "r",
    "3": "l",
    "4": "d",
}


def build_chinese_romanized_corpora(raw_zh: str, n_tokens: int = 15000):
    # Extract contiguous Chinese character clauses (splitting on punctuation)
    clauses = re.findall(r"[\u4e00-\u9fff]+", raw_zh)

    mono_toneless = []
    mono_toned = []
    compound_toned = []

    rng = random.Random(2026)

    for cl in clauses:
        py_list = pinyin(cl, style=Style.TONE3, errors="ignore")
        sylls_plain = []
        sylls_toned = []
        for item in py_list:
            if not item:
                continue
            s = item[0].lower()
            tone_digit = s[-1] if s and s[-1].isdigit() else ""
            base = re.sub(r"[^a-z]", "", s)
            if not base:
                continue
            t_suf = TONE_SUFFIX_MAP.get(tone_digit, "")
            sylls_plain.append(base)
            sylls_toned.append(base + t_suf)

        mono_toneless.extend(sylls_plain)
        mono_toned.extend(sylls_toned)

        # Build natural 1-to-2 syllable Classical/Early Mandarin prosodic words:
        # In Classical Chinese herbal/medical prose (Huangdi Neijing / Shennong Bencaojing),
        # ~55% of words are monosyllabic particles/verbs and ~45% are disyllabic binomes/herbal terms
        i = 0
        while i < len(sylls_toned):
            if i + 1 < len(sylls_toned) and rng.random() < 0.42:
                compound_toned.append(sylls_toned[i] + sylls_toned[i+1])
                i += 2
            else:
                compound_toned.append(sylls_toned[i])
                i += 1

        if len(mono_toneless) >= n_tokens + 2000 and len(compound_toned) >= n_tokens + 2000:
            break

    return (
        mono_toneless[:n_tokens],
        mono_toned[:n_tokens],
        compound_toned[:n_tokens],
    )


def main():
    print("Running 07_east_asian_syllable_test.py ...")
    raw_zh = acquire_classical_chinese_medical_corpus()
    mono_plain, mono_toned, comp_toned = build_chinese_romanized_corpora(raw_zh, 15000)

    zl_folios = parse_ivtff_file(CORPUS_DIR / "ZL3b-n.txt")
    vms_words = [w for f in zl_folios.values() for w in f.paragraph_words][:15000]

    corpora = [
        ("Voynich Original (ZL3b 15k)", vms_words),
        ("Classical Chinese Medical: Toneless Monosyllable", mono_plain),
        ("Classical Chinese Medical: Toned Monosyllable (RPA-style)", mono_toned),
        ("Classical Chinese Medical: 1-2 Syll. Toned Compounds", comp_toned),
    ]

    results = []
    print(f"\n{'Corpus':<54} | {'Vocab':>5} | {'H1':>4} | {'h2':>4} | {'DAG%':>5} | {'Zipf':>4} | {'Fano':>4} | {'Rep%':>4} | {'Lev1%':>5} | {'TopMI':>6}")
    print("-" * 122)
    for name, wlist in corpora:
        ev = info02.evaluate_corpus(name, wlist, limit=15000)
        dag = slot04.compute_optimal_dag_forward_ratio(wlist, top_k_chars=22, steps=10000)
        ev["dag_forward_pct"] = dag["dag_forward_pct"]
        ev["optimal_slot_order"] = "".join(dag["optimal_slot_order"][:16])
        ev["topical_keyword_excess_MI_bits"] = crypt03.compute_topical_clustering_mi(wlist, block_size=500)
        ev["sample_first_12_tokens"] = wlist[:12]
        results.append(ev)
        print(
            f"{name:<54} | {ev['vocab_size']:>5} | {ev['H1_no_space']:>4.2f} | {ev['h2_stream']:>4.2f} | "
            f"{ev['dag_forward_pct']:>5.1f} | {ev['zipf_alpha']:>4.2f} | {ev['fano_len_dispersion']:>4.2f} | "
            f"{ev['exact_adjacent_repeat_pct']:>4.2f} | {ev['adjacent_lev1_pct']:>5.2f} | {ev['topical_keyword_excess_MI_bits']:>6.4f}"
        )

    (OUT_DIR / "07_east_asian_syllable_test.json").write_text(
        json.dumps({"benchmarks": results}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved 07_east_asian_syllable_test.json")


if __name__ == "__main__":
    main()
