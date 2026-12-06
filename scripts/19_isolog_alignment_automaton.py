"""
19_isolog_alignment_automaton.py
Phase V - Attack 1:
Dynamic Programming (Needleman-Wunsch) Sequence Alignment of all 157 Cross-Folio
Homophonic Isolog Line Pairs to Extract In-Situ Substitution Equations!

When two lines on different folios share the same Canonical Lexeme sequence (VL-001..300)
using different surface spellings (e.g. f76v.11 vs f108v.35), aligning them slot-by-slot
via Needleman-Wunsch extracts empirical equivalences w_1 === w_2 proven directly by parallel
context inside the manuscript!

Decomposes every extracted in-situ substitution pair (w_1, w_2) into 4 structural mutation classes:
1. Pure Prefix Alternation (same core+suffix, different prefix: e.g. shedam <-> lchedam, qokedy <-> okedy)
2. Pure Minim/Loop Allography (e <-> ee, i <-> ii, aiin <-> ain: e.g. qokedy <-> qokeedy)
3. Gallows/Bench Alternation (ch <-> sh, k <-> t, cth <-> ckh: e.g. chedy <-> shedy, qokedy <-> qotedy)
4. Pure Suffix Alternation (same prefix+core, different coda: e.g. qokeey <-> qokedy <-> qokaiin)
5. Cross-Scribe Table Shift (comparing Scribe 2 Balneological vs Scribe 3 Starred Recipes!)
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np

from ivtff_parser import parse_ivtff_file

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
OUT_DIR = BASE_DIR / "outputs"


def needleman_wunsch_lexeme_align(
    words1: List[str], lex1: List[str],
    words2: List[str], lex2: List[str],
    match_score: float = 3.0,
    mismatch_score: float = -1.5,
    gap_penalty: float = -1.2,
) -> List[Tuple[str, str, str, str]]:
    """
    Aligns two Voynich lines by their Canonical Lexeme sequences (lex1, lex2).
    Returns aligned tuples (w1, l1, w2, l2) for non-gap positions where l1 == l2!
    """
    n, m = len(words1), len(words2)
    dp = np.zeros((n + 1, m + 1), dtype=np.float64)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)  # 1: diag, 2: up, 3: left

    for i in range(1, n + 1):
        dp[i, 0] = i * gap_penalty
        ptr[i, 0] = 2
    for j in range(1, m + 1):
        dp[0, j] = j * gap_penalty
        ptr[0, j] = 3

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sc = match_score if lex1[i - 1] == lex2[j - 1] else mismatch_score
            diag = dp[i - 1, j - 1] + sc
            up = dp[i - 1, j] + gap_penalty
            left = dp[i, j - 1] + gap_penalty
            if diag >= up and diag >= left:
                dp[i, j] = diag
                ptr[i, j] = 1
            elif up >= left:
                dp[i, j] = up
                ptr[i, j] = 2
            else:
                dp[i, j] = left
                ptr[i, j] = 3

    aligned_matches = []
    i, j = n, m
    while i > 0 and j > 0:
        p = ptr[i, j]
        if p == 1:
            if lex1[i - 1] == lex2[j - 1]:
                aligned_matches.append((words1[i - 1], lex1[i - 1], words2[j - 1], lex2[j - 1]))
            i -= 1
            j -= 1
        elif p == 2:
            i -= 1
        else:
            j -= 1
    aligned_matches.reverse()
    return aligned_matches


def classify_substitution_mechanism(w1: str, w2: str) -> str:
    if w1 == w2:
        return "EXACT_IDENTITY"
    # 1. Pure minim/loop count difference (e/ee/eee, i/ii/iii, o/oo)
    s1 = re.sub(r"([eioa])\1+", r"\1", w1)
    s2 = re.sub(r"([eioa])\1+", r"\1", w2)
    if s1 == s2:
        return "MINIM_LOOP_ALLOGRAPH (連鉤/豎筆數自由變體: e<->ee, i<->ii)"

    # 2. Pure prefix addition/swap (last 3+ chars identical!)
    if len(w1) >= 4 and len(w2) >= 4 and w1[-3:] == w2[-3:] and w1[:-3] != w2[:-3]:
        # Check if core bench/gallows merely swapped ch<->sh or k<->t
        b1 = w1.replace("sh", "ch").replace("t", "k")
        b2 = w2.replace("sh", "ch").replace("t", "k")
        if b1 == b2:
            return "BENCH_GALLOWS_SWAP (連拱/絞架對偶替換: ch<->sh, k<->t)"
        return "PREFIX_TABLE_SHIFT (同詞尾、前綴表切換: 如 qo-<->o-<->l-<->∅)"

    # 3. Bench / Gallows consonant alternation anywhere with same frame
    b1 = re.sub(r"([eioa])\1+", r"\1", w1).replace("sh", "ch").replace("t", "k").replace("p", "k").replace("f", "k")
    b2 = re.sub(r"([eioa])\1+", r"\1", w2).replace("sh", "ch").replace("t", "k").replace("p", "k").replace("f", "k")
    if b1 == b2:
        return "BENCH_GALLOWS_SWAP (連拱/絞架對偶替換: ch<->sh, k<->t)"

    # 4. Pure suffix alternation (first 3+ chars identical!)
    if len(w1) >= 4 and len(w2) >= 4 and w1[:3] == w2[:3]:
        return "SUFFIX_CODA_SHIFT (同前綴核心、詞尾表切換: 如 -edy<->-eey<->-aiin)"

    return "FULL_SUPPLETIVE_HOMOPHONE (跨子表完全異形同音詞: 如 daiin<->chedy, ar<->aiin)"


def main():
    print("Running 19_isolog_alignment_automaton.py ...")
    folios = parse_ivtff_file(CORPUS_DIR / "ZL3b-n.txt")
    d16 = json.loads((OUT_DIR / "16_canonical_lexicon_and_isologs.json").read_text(encoding="utf-8"))

    # Rebuild full word -> lexeme_id lookup from CSV
    import csv
    w2lex = {}
    # Note: 16_canonical_lexicon_and_isologs.py also clusters all words; let's re-invoke build_canonical_lexicon cleanly
    from importlib import util as import_util
    spec16 = import_util.spec_from_file_location("lex16", BASE_DIR / "scripts" / "16_canonical_lexicon_and_isologs.py")
    lex16 = import_util.module_from_spec(spec16)
    spec16.loader.exec_module(lex16)
    _, w2lex = lex16.build_canonical_lexicon(folios, n_lexemes=300)

    # Re-collect all 157 homophonic isolog pairs across the manuscript!
    lines_meta = []
    for f in folios.values():
        for loc in f.loci:
            if loc.locus_type == "P" and len(loc.words_strict) >= 6:
                ws = loc.words_strict
                lseq = [w2lex.get(w, w) for w in ws]
                lines_meta.append({
                    "ref": f"{f.folio}.{loc.locus_id}",
                    "folio": f.folio,
                    "sec": f.section,
                    "hand": f.hand,
                    "words": ws,
                    "wset": set(w for w in ws if len(w) >= 3),
                    "lseq": lseq,
                    "lset": set(lseq),
                })

    lex_df = Counter(lx for lm in lines_meta for lx in lm["lset"])
    inv = defaultdict(list)
    for idx, lm in enumerate(lines_meta):
        for lx in lm["lset"]:
            if lex_df[lx] <= 450:
                inv[lx].append(idx)

    seen = set()
    isolog_pairs = []
    for members in inv.values():
        for ii in range(len(members)):
            i = members[ii]
            for jj in range(ii + 1, len(members)):
                j = members[jj]
                if lines_meta[i]["folio"] == lines_meta[j]["folio"]:
                    continue
                pk = (i, j) if i < j else (j, i)
                if pk in seen:
                    continue
                seen.add(pk)
                la, lb = lines_meta[i], lines_meta[j]
                inter = len(la["lset"] & lb["lset"])
                if inter < 4:
                    continue
                jl = inter / len(la["lset"] | lb["lset"])
                if jl >= 0.55:
                    js = len(la["wset"] & lb["wset"]) / max(1, len(la["wset"] | lb["wset"]))
                    if jl - js >= 0.25:
                        isolog_pairs.append((la, lb, jl, js))

    # Align all 157 pairs via Needleman-Wunsch!
    sub_equations = Counter()
    mech_counts = Counter()
    prefix_swaps = Counter()
    scribe2_vs_3_shifts = Counter()
    sample_alignments = []

    for la, lb, jl, js in sorted(isolog_pairs, key=lambda x: x[2] - x[3], reverse=True):
        aligned = needleman_wunsch_lexeme_align(la["words"], la["lseq"], lb["words"], lb["lseq"])
        if len(aligned) >= 3 and len(sample_alignments) < 8:
            sample_alignments.append({
                "line_a_ref": f"{la['folio']} (Sec={la['sec']}, Hand={la['hand']})",
                "line_b_ref": f"{lb['folio']} (Sec={lb['sec']}, Hand={lb['hand']})",
                "lexeme_jaccard": round(jl, 3),
                "surface_jaccard": round(js, 3),
                "aligned_slot_equations": [f"{w1} === {w2} [{lx}]" for w1, lx, w2, _ in aligned],
            })

        for w1, lx, w2, _ in aligned:
            if w1 == w2:
                mech_counts["EXACT_IDENTITY (完全同字)"] += 1
                continue
            pair_sorted = tuple(sorted([w1, w2]))
            sub_equations[f"{pair_sorted[0]} === {pair_sorted[1]} ({lx})"] += 1
            mech = classify_substitution_mechanism(w1, w2)
            mech_counts[mech] += 1

            # Extract concrete prefix alternation if last 3 chars match
            if len(w1) >= 4 and len(w2) >= 4 and w1[-3:] == w2[-3:] and w1[:-3] != w2[:-3]:
                p_pair = tuple(sorted([w1[:-3] or "∅", w2[:-3] or "∅"]))
                prefix_swaps[f"{p_pair[0]}- <-> {p_pair[1]}-"] += 1

            # Track directional Scribe 2 (Balneological) -> Scribe 3 (Starred Recipes) preference!
            if la["hand"] == "2" and lb["hand"] == "3":
                scribe2_vs_3_shifts[f"Hand2:{w1} -> Hand3:{w2}"] += 1
            elif la["hand"] == "3" and lb["hand"] == "2":
                scribe2_vs_3_shifts[f"Hand2:{w2} -> Hand3:{w1}"] += 1

    tot_non_ident = sum(v for k, v in mech_counts.items() if not k.startswith("EXACT"))
    mech_pcts = {
        k: {"count": v, "pct_of_substitutions": round(v / max(1, tot_non_ident) * 100, 2)}
        for k, v in mech_counts.most_common() if not k.startswith("EXACT")
    }

    print(f"Aligned {len(isolog_pairs)} Cross-Folio Homophonic Isolog Pairs -> Extracted {tot_non_ident} In-Situ Non-Identical Word Substitutions!")
    for k, d in mech_pcts.items():
        print(f"  {k:<58}: {d['count']:>3} ({d['pct_of_substitutions']:>5.1f}%)")
    print("Top In-Situ Substitution Equations:", sub_equations.most_common(12))
    print("Top Prefix Table Swaps:", prefix_swaps.most_common(10))

    out_json = {
        "isolog_pairs_aligned": len(isolog_pairs),
        "exact_identity_slots": mech_counts["EXACT_IDENTITY (完全同字)"],
        "non_identical_in_situ_substitutions": tot_non_ident,
        "mutation_mechanism_breakdown": mech_pcts,
        "top25_in_situ_word_equations": sub_equations.most_common(25),
        "top15_prefix_table_swaps": prefix_swaps.most_common(15),
        "top15_hand2_to_hand3_shifts": scribe2_vs_3_shifts.most_common(15),
        "sample_needleman_wunsch_alignments": sample_alignments,
    }
    (OUT_DIR / "19_isolog_alignment_automaton.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved 19_isolog_alignment_automaton.json")


if __name__ == "__main__":
    main()
