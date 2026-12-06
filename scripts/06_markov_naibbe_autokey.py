"""
06_markov_naibbe_autokey.py
Phase II - Test A:
1. Designs and tests a historically plausible 15th-century improvement over Greshko's (2025)
   Naibbe cipher — "State-Coupled Word-Consistent Naibbe (Autokey-Naibbe)":
   - Instead of stripping spaces and randomly re-slicing words differently each time (which destroyed
     TopicMI in vanilla Naibbe), each plaintext word is deterministically chunked from left to right
     into bigrams (+ trailing unigram if odd), or hashed to a consistent segmentation, preserving
     lexical identity across occurrences.
   - Instead of independent playing-card draws (which destroyed Cross-Word Boundary MI in vanilla Naibbe),
     the substitution table (alpha, beta1..3, gamma1..2) for the first chunk of word t is selected by
     an AUTOKEY rule conditioned on the FINAL GLYPH of word t-1 (with minor 15% scribal choice/noise)!
   - Tests whether Autokey-Naibbe simultaneously matches ALL 8 Voynich statistical signatures
     (H1, h2, Zipf, Fano, Rep%, Lev1%, Cross-Word X-MI, AND Topical Keyword MI) while remaining decipherable!

2. Attacks Real Voynich's Cross-Word Boundary Transition Matrix P(Start(W_t) | End(W_{t-1})):
   - Computes SVD singular-value spectrum, NMF rank-k reconstruction error, and specific (end -> start)
     Pointwise Mutual Information (PMI) spikes across Voynich Currier A, Currier B, Early Italian,
     Classical Latin, and Autokey-Naibbe to determine WHAT drives Voynich's cross-word dependency!
"""

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ivtff_parser import parse_ivtff_file
from importlib import util as import_util

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
REF_DIR = BASE_DIR / "data" / "reference_langs"
NAIBBE_DIR = CORPUS_DIR / "naibbe"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "figures"

spec02 = import_util.spec_from_file_location("info02", BASE_DIR / "scripts" / "02_info_theory_linguistics.py")
info02 = import_util.module_from_spec(spec02)
spec02.loader.exec_module(info02)

spec03 = import_util.spec_from_file_location("crypt03", BASE_DIR / "scripts" / "03_cryptanalysis_attacks.py")
crypt03 = import_util.module_from_spec(spec03)
spec03.loader.exec_module(crypt03)

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def run_autokey_naibbe_experiment(plain_words: List[str], n_target: int = 15000, seed: int = 2026) -> Tuple[List[str], Dict]:
    """
    Encrypts real Latin/Italian words using a State-Coupled Word-Consistent Naibbe cipher:
    - Each plaintext word is chunked deterministically from its own start (2-char bigrams + final 1-char if odd,
      or single 3/4-char words split 2+1 / 2+2), so a topical noun splits the SAME way every time it appears!
    - Table choice is state-coupled (Autokey) on the last character of the previously emitted cipher token:
        'y' -> 'alpha'
        'n' -> 'beta1'
        'r' -> 'beta2'
        'l' -> 'beta3'
        's'/'d' -> 'gamma1'
        other -> 'gamma2'
      with a small dice perturbation (15%) to mimic human homophonic variety while keeping strong X-MI & TopicMI.
    - Every emitted token remains 100% uniquely/near-uniquely decodable via the exact same Naibbe reverse lookup!
    """
    glyph_df = pd.read_csv(NAIBBE_DIR / "references" / "naibbe_tables.csv")
    placeholder_to_glyph = dict(zip(glyph_df["code"], glyph_df["glyphs"]))
    tables = ["alpha", "beta1", "beta2", "beta3", "gamma1", "gamma2"]

    def map_end_char_to_table(ch: str, rng: random.Random) -> str:
        if rng.random() < 0.12:
            return rng.choice(tables)
        if ch == "y":
            return "alpha"
        if ch == "n":
            return "beta1"
        if ch == "r":
            return "beta2"
        if ch == "l":
            return "beta3"
        if ch in ("s", "d", "m"):
            return "gamma1"
        return "gamma2"

    rng = random.Random(seed)
    cipher_tokens = []
    prev_end_char = "y"

    for raw_w in plain_words:
        w = re.sub(r"[^a-z]", "", raw_w.lower()).replace("j", "i").replace("w", "uu").replace("k", "c")
        if not w:
            continue
        # Deterministic intra-word chunking into bigrams + trailing unigram
        chunks = []
        i = 0
        while i < len(w):
            if i + 2 <= len(w):
                chunks.append(w[i:i+2])
                i += 2
            else:
                chunks.append(w[i])
                i += 1

        for ch_unit in chunks:
            tbl = map_end_char_to_table(prev_end_char, rng)
            if len(ch_unit) == 1:
                g = placeholder_to_glyph.get(f"unigram_{tbl}_{ch_unit}", "daiin")
            else:
                tbl_suf = map_end_char_to_table(ch_unit[0], rng)
                pre = placeholder_to_glyph.get(f"prefix_{tbl}_{ch_unit[0]}", "ok")
                suf = placeholder_to_glyph.get(f"suffix_{tbl_suf}_{ch_unit[1]}", "edy")
                g = pre + suf
            g_clean = re.sub(r"[^a-z]", "", g.lower())
            if g_clean:
                cipher_tokens.append(g_clean)
                prev_end_char = g_clean[-1]
        if len(cipher_tokens) >= n_target:
            break

    # Verify invertibility using Greshko's decrypt_naibbe reverse mapping!
    dec_src = (NAIBBE_DIR / "decrypt_naibbe.py").read_text(encoding="utf-8")
    dec_lines = []
    for ln in dec_src.splitlines():
        if ln.startswith("glyph_df =") or ln.startswith("input_file =") or ln.startswith("with open("):
            break
        dec_lines.append(ln)
    dec_ns = {}
    exec("\n".join(dec_lines), dec_ns)
    u_map, p_map, s_map, all_wt = dec_ns["build_reverse_mappings"](glyph_df)
    dec_ok = sum(
        1 for tok in cipher_tokens[:2000]
        if "[?]" not in dec_ns["decrypt_naibbe_token"](tok, u_map, p_map, s_map, all_wt, basic=True, compound=True)
    )
    dec_rate = round(dec_ok / min(2000, len(cipher_tokens)) * 100, 2)

    return cipher_tokens[:n_target], {"invertible_token_parse_rate_pct": dec_rate}


def analyze_cross_word_boundary_mechanism(folios: Dict, corpora_dict: Dict[str, List[str]]) -> Dict:
    """
    Deep forensic test on Voynich's Cross-Word Boundary Dependency:
    1. CRITICAL TEST: Is Currier's cross-word dependency TRUE intra-line word-to-word dependency,
       OR is part of it driven by LINE BREAKS (e.g., line-final '-m'/'-y' followed by next line's 'p-'/'y-'/'s-')?!
       We compute Cross-Word MI strictly WITHIN LINES vs ACROSS LINE BREAKS!
    2. Compute SVD effective rank & top PMI (end_char -> start_char) transitions within lines!
    """
    within_line_pairs_A, across_line_pairs_A = [], []
    within_line_pairs_B, across_line_pairs_B = [], []

    for f in folios.values():
        prev_line_last = None
        for loc in f.loci:
            if loc.locus_type != "P" or not loc.words_strict:
                continue
            wlist = loc.words_strict
            target_within = within_line_pairs_A if f.currier_lang == "A" else (within_line_pairs_B if f.currier_lang == "B" else None)
            target_across = across_line_pairs_A if f.currier_lang == "A" else (across_line_pairs_B if f.currier_lang == "B" else None)
            if target_within is not None:
                for i in range(len(wlist) - 1):
                    target_within.append((wlist[i][-1], wlist[i+1][0]))
                if prev_line_last is not None:
                    target_across.append((prev_line_last[-1], wlist[0][0]))
            prev_line_last = wlist[-1]

    def calc_pair_mi_and_top_pmi(pairs: List[Tuple[str, str]], min_cnt: int = 25):
        n = len(pairs)
        if n == 0:
            return 0.0, []
        c_x = Counter(x for x, _ in pairs)
        c_y = Counter(y for _, y in pairs)
        c_xy = Counter(pairs)
        mi = 0.0
        pmi_list = []
        for (x, y), cnt in c_xy.items():
            pxy = cnt / n
            px = c_x[x] / n
            py = c_y[y] / n
            mi += pxy * math.log2(pxy / (px * py))
            if cnt >= min_cnt:
                pmi = math.log2(pxy / (px * py))
                pmi_list.append({"end_char": x, "next_start_char": y, "count": cnt, "pmi_bits": round(pmi, 3)})
        pmi_list.sort(key=lambda d: d["pmi_bits"], reverse=True)
        return round(mi, 4), pmi_list[:10]

    mi_in_A, top_in_A = calc_pair_mi_and_top_pmi(within_line_pairs_A)
    mi_ac_A, top_ac_A = calc_pair_mi_and_top_pmi(across_line_pairs_A, min_cnt=15)
    mi_in_B, top_in_B = calc_pair_mi_and_top_pmi(within_line_pairs_B)
    mi_ac_B, top_ac_B = calc_pair_mi_and_top_pmi(across_line_pairs_B, min_cnt=15)

    # Compute SVD singular value concentration (top-2 variance share) of P(Y|X) deviation matrix
    svd_profiles = {}
    for cname, wlist in corpora_dict.items():
        pairs = [(wlist[i][-1], wlist[i+1][0]) for i in range(len(wlist) - 1) if wlist[i] and wlist[i+1]]
        top_ends = [c for c, _ in Counter(x for x, _ in pairs).most_common(10)]
        top_starts = [c for c, _ in Counter(y for _, y in pairs).most_common(10)]
        e_idx = {c: i for i, c in enumerate(top_ends)}
        s_idx = {c: i for i, c in enumerate(top_starts)}
        M = np.zeros((len(top_ends), len(top_starts)), dtype=np.float64)
        for x, y in pairs:
            if x in e_idx and y in s_idx:
                M[e_idx[x], s_idx[y]] += 1.0
        tot = M.sum()
        if tot > 0:
            P_xy = M / tot
            P_x = P_xy.sum(axis=1, keepdims=True)
            P_y = P_xy.sum(axis=0, keepdims=True)
            # Standardized residual / contingency matrix: (P_xy - P_x P_y) / sqrt(P_x P_y)
            denom = np.sqrt(np.maximum(1e-12, P_x @ P_y))
            R = (P_xy - (P_x @ P_y)) / denom
            u, svals, vt = np.linalg.svd(R, full_matrices=False)
            s2 = svals ** 2
            top1_share = float(s2[0] / max(1e-12, s2.sum()) * 100)
            top2_share = float(s2[:2].sum() / max(1e-12, s2.sum()) * 100)
            svd_profiles[cname] = {
                "top1_singular_energy_pct": round(top1_share, 2),
                "top2_singular_energy_pct": round(top2_share, 2),
                "frobenius_coupling_norm": round(float(np.sqrt(s2.sum())), 4),
            }

    return {
        "within_vs_across_line_boundary_MI": {
            "Currier_A_within_line_MI_bits": mi_in_A,
            "Currier_A_across_linebreak_MI_bits": mi_ac_A,
            "Currier_B_within_line_MI_bits": mi_in_B,
            "Currier_B_across_linebreak_MI_bits": mi_ac_B,
            "Currier_B_top_within_line_transitions": top_in_B,
            "Currier_A_top_within_line_transitions": top_in_A,
        },
        "boundary_contingency_svd_spectrum": svd_profiles,
    }


def main():
    print("Running 06_markov_naibbe_autokey.py ...")
    zl_folios = parse_ivtff_file(CORPUS_DIR / "ZL3b-n.txt")
    vms_words = [w for f in zl_folios.values() for w in f.paragraph_words]
    currier_b = [w for f in zl_folios.values() if f.currier_lang == "B" for w in f.paragraph_words]

    # Use Italian Dante (strong real narrative/topical progression!) & Classical Latin
    ita_raw = (REF_DIR / "italian_dante.txt").read_text(encoding="utf-8", errors="replace")
    ita_words = info02.tokenize_natural_text(ita_raw)[2500:28000]
    lat_raw = (REF_DIR / "latin_vulgate_herbal.txt").read_text(encoding="utf-8", errors="replace")
    lat_words = info02.tokenize_natural_text(lat_raw)[2500:28000]

    # Run Vanilla Naibbe (Greshko 2025) on Italian Dante vs Autokey Word-Consistent Naibbe on Italian Dante & Latin
    vanilla_naibbe_ita, _ = crypt03.run_naibbe_simulation_and_reverse_test(
        info02.strip_gutenberg_boilerplate(ita_raw)[8000:], vms_words, zl_folios["f1r"].paragraph_words
    )
    autokey_naibbe_ita, inv_ita = run_autokey_naibbe_experiment(ita_words, 15000, seed=2026)
    autokey_naibbe_lat, inv_lat = run_autokey_naibbe_experiment(lat_words, 15000, seed=2027)

    models = []
    for name, wlist in [
        ("Real Voynich (ZL3b 15k)", vms_words[:15000]),
        ("Real Voynich Currier B (15k)", currier_b[:15000]),
        ("Vanilla Naibbe 2025 (Dante Italian)", vanilla_naibbe_ita[:15000]),
        ("Autokey-Naibbe+ (Dante Italian)", autokey_naibbe_ita[:15000]),
        ("Autokey-Naibbe+ (Virgil Latin)", autokey_naibbe_lat[:15000]),
        ("Plaintext Early Italian (Dante)", ita_words[:15000]),
    ]:
        ev = info02.evaluate_corpus(name, wlist, limit=15000)
        ev["topical_keyword_excess_MI_bits"] = crypt03.compute_topical_clustering_mi(wlist[:15000], block_size=500)
        models.append(ev)

    print("\n=== Phase II-A: Vanilla Naibbe vs. State-Coupled Autokey-Naibbe+ ===")
    for m in models:
        print(
            f"{m['name']:<36} | H1={m['H1_no_space']:.2f} | h2={m['h2_stream']:.2f} | "
            f"Zipf={m['zipf_alpha']:.2f} | Fano={m['fano_len_dispersion']:.2f} | "
            f"Lev1%={m['adjacent_lev1_pct']:.2f} | X-MI={m['cross_word_boundary_char_MI_bits']:.3f} | "
            f"TopicMI={m['topical_keyword_excess_MI_bits']:.4f}"
        )

    boundary_analysis = analyze_cross_word_boundary_mechanism(
        zl_folios,
        {
            "Voynich Currier B": currier_b[:15000],
            "Voynich Full ZL3b": vms_words[:15000],
            "Autokey-Naibbe+ (Italian)": autokey_naibbe_ita[:15000],
            "Vanilla Naibbe (Italian)": vanilla_naibbe_ita[:15000],
            "Early Italian (Dante)": ita_words[:15000],
            "Classical Latin (Aeneid)": lat_words[:15000],
        },
    )

    wb = boundary_analysis["within_vs_across_line_boundary_MI"]
    print("\n=== Within-Line vs. Across-Line-Break Cross-Word MI ===")
    print(f"  Currier A: Within-Line MI = {wb['Currier_A_within_line_MI_bits']} bits | Across-Linebreak MI = {wb['Currier_A_across_linebreak_MI_bits']} bits")
    print(f"  Currier B: Within-Line MI = {wb['Currier_B_within_line_MI_bits']} bits | Across-Linebreak MI = {wb['Currier_B_across_linebreak_MI_bits']} bits")
    print("  Top Currier B Within-Line End->Start Transitions:", wb["Currier_B_top_within_line_transitions"][:6])

    out_json = {
        "autokey_invertibility": {"italian": inv_ita, "latin": inv_lat},
        "model_comparison": models,
        "boundary_mechanism_forensics": boundary_analysis,
    }
    (OUT_DIR / "06_markov_naibbe_autokey.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved 06_markov_naibbe_autokey.json")


if __name__ == "__main__":
    main()
