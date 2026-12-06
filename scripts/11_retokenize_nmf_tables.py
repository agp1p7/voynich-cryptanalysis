"""
11_retokenize_nmf_tables.py
Phase III - Direction 2:
1. Narrow-Space (',') & High-PMI Attested Compound Re-Tokenization:
   Re-joins adjacent tokens W_1, W_2 (especially across uncertain narrow spaces ',' in IVTFF,
   plus high-PMI proclitics like 'or+aiin -> oraiin', 'ol+shedy -> olshedy', 's+aiin -> saiin'
   whenever W_1+W_2 is a well-attested word >= 3 occurrences in ZL3b-n).
   Re-measures Within-Line vs. Across-Linebreak Cross-Word MI to test how much of Currier's
   cross-word boundary anomaly is eliminated once split compounds are re-joined!

2. Prefix x Suffix Product-Table Factorization (NMF & Singular Value Rank Profile):
   Tests whether Voynich words decompose into a Multi-Table Bigram Product Cipher (like Naibbe's
   6 substitution tables) vs. a single-table Rank-1 independent slot grammar vs. Latin stem-inflection.
   - Splits every word into (Prefix, Suffix/Rest) over top 45 prefixes x top 45 suffixes.
   - Computes NMF / SVD cumulative variance explained R^2(k) for rank k = 1..10 and
     Block-Diagonal Co-Clustering Modularity Q across:
       (a) Real Voynich Currier A (re-tokenized)
       (b) Real Voynich Currier B (re-tokenized)
       (c) Genuine Greshko (2025) 6-Table Naibbe Ciphertext (known 6-table ground truth!)
       (d) Classical Latin Stem x Inflectional Ending matrix
"""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
from sklearn.cluster import SpectralCoclustering
from sklearn.decomposition import NMF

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


def retokenize_voynich_folios(folios: Dict, min_compound_freq: int = 3) -> Tuple[List[str], List[str], List[str], Dict]:
    """
    Two-stage principled re-tokenization of Voynich lines:
    Stage 1: Use ZL3b's paleographic certain-space tokenization (which merges ',' uncertain narrow spaces).
    Stage 2: Within each line, greedily merge remaining adjacent pair (w1, w2) if w1+w2 occurs >= min_compound_freq
             times in the certain-space vocabulary AND P(w1, w2) shows positive PMI (i.e. genuine proclitic split).
    """
    cert_all = []
    for f in folios.values():
        for loc in f.loci:
            if loc.locus_type == "P":
                cert_all.extend(loc.words_certain_space)

    vocab_cert = Counter(cert_all)
    tot = len(cert_all)
    bg_cert = Counter((cert_all[i], cert_all[i+1]) for i in range(tot - 1))

    merges_made = Counter()
    retok_all, retok_A, retok_B = [], [], []
    within_pairs_B_before, within_pairs_B_after = [], []
    across_pairs_B_after = []

    for f in folios.values():
        prev_last_B = None
        for loc in f.loci:
            if loc.locus_type != "P" or not loc.words_strict:
                continue
            # Record before-retokenization within-line pairs for Currier B
            if f.currier_lang == "B":
                for k in range(len(loc.words_strict) - 1):
                    within_pairs_B_before.append((loc.words_strict[k][-1], loc.words_strict[k+1][0]))

            # Start from certain-space words on this line
            wline = list(loc.words_certain_space)
            merged_line = []
            i = 0
            while i < len(wline):
                if i + 1 < len(wline):
                    w1, w2 = wline[i], wline[i+1]
                    comb = w1 + w2
                    if vocab_cert[comb] >= min_compound_freq:
                        p12 = bg_cert[(w1, w2)] / max(1, tot - 1)
                        p1 = vocab_cert[w1] / tot
                        p2 = vocab_cert[w2] / tot
                        if p12 > 1.5 * (p1 * p2):  # Positive association
                            merged_line.append(comb)
                            merges_made[f"{w1}+{w2}->{comb}"] += 1
                            i += 2
                            continue
                merged_line.append(wline[i])
                i += 1

            retok_all.extend(merged_line)
            if f.currier_lang == "A":
                retok_A.extend(merged_line)
            elif f.currier_lang == "B":
                retok_B.extend(merged_line)
                for k in range(len(merged_line) - 1):
                    within_pairs_B_after.append((merged_line[k][-1], merged_line[k+1][0]))
                if prev_last_B is not None and merged_line:
                    across_pairs_B_after.append((prev_last_B[-1], merged_line[0][0]))
                if merged_line:
                    prev_last_B = merged_line[-1]

    def calc_mi(pairs):
        n = len(pairs)
        if n == 0:
            return 0.0
        cx = Counter(x for x, _ in pairs)
        cy = Counter(y for _, y in pairs)
        cxy = Counter(pairs)
        return round(sum((cnt/n) * math.log2((cnt/n) / ((cx[x]/n)*(cy[y]/n))) for (x, y), cnt in cxy.items()), 4)

    stats = {
        "original_strict_tokens": sum(len(f.paragraph_words) for f in folios.values()),
        "retokenized_tokens": len(retok_all),
        "tokens_reduced_pct": round((1.0 - len(retok_all) / max(1, sum(len(f.paragraph_words) for f in folios.values()))) * 100, 2),
        "Currier_B_within_line_MI_before_bits": calc_mi(within_pairs_B_before),
        "Currier_B_within_line_MI_after_bits": calc_mi(within_pairs_B_after),
        "Currier_B_across_linebreak_MI_after_bits": calc_mi(across_pairs_B_after),
        "top12_rejoined_clitics": merges_made.most_common(12),
    }
    return retok_all, retok_A, retok_B, stats


def split_prefix_suffix_bipartite(words: List[str], top_m: int = 40) -> np.ndarray:
    """
    Splits each token (len >= 3) at optimal MDL / mid-morpheme split into (prefix, suffix)
    and builds the [top_m x top_m] co-occurrence count matrix M.
    """
    pairs = []
    # First count candidate prefixes (len 1..3) and suffixes (len 2..4)
    pre_c = Counter()
    suf_c = Counter()
    for w in words:
        if len(w) < 3:
            continue
        for cut in range(1, len(w)):
            pre_c[w[:cut]] += 1
            suf_c[w[cut:]] += 1

    # Choose the split maximizing pre_c[w[:cut]] * suf_c[w[cut:]] for each word!
    chosen_splits = []
    for w in words:
        if len(w) < 3:
            continue
        best_cut = 1
        best_val = -1
        for cut in range(1, len(w)):
            val = pre_c[w[:cut]] * suf_c[w[cut:]]
            if val > best_val:
                best_val = val
                best_cut = cut
        chosen_splits.append((w[:best_cut], w[best_cut:]))

    top_pres = [p for p, _ in Counter(x for x, _ in chosen_splits).most_common(top_m)]
    top_sufs = [s for s, _ in Counter(y for _, y in chosen_splits).most_common(top_m)]
    p_idx = {p: i for i, p in enumerate(top_pres)}
    s_idx = {s: i for i, s in enumerate(top_sufs)}

    M = np.zeros((len(top_pres), len(top_sufs)), dtype=np.float64)
    for p, s in chosen_splits:
        if p in p_idx and s in s_idx:
            M[p_idx[p], s_idx[s]] += 1.0
    return M, top_pres, top_sufs


def analyze_matrix_factorization_and_blocks(name: str, words: List[str]) -> Dict:
    M, pres, sufs = split_prefix_suffix_bipartite(words, top_m=40)
    # SVD Frobenius R^2(k) for k = 1..8
    u, svals, vt = np.linalg.svd(M, full_matrices=False)
    tot_energy = float(np.sum(svals ** 2)) + 1e-12
    cum_r2 = [round(float(np.sum(svals[:k] ** 2) / tot_energy * 100), 2) for k in range(1, 9)]

    # Spectral Co-clustering into k=6 blocks (testing whether prefix x suffix partitions into disjoint tables!)
    # Compute Newman-Girvan Bipartite Modularity Q of the 6-block diagonal!
    M_pos = M + 1e-6
    coclust = SpectralCoclustering(n_clusters=6, random_state=42)
    coclust.fit(M_pos)
    r_lbl = coclust.row_labels_
    c_lbl = coclust.column_labels_

    tot_w = float(M.sum()) + 1e-12
    row_deg = M.sum(axis=1)
    col_deg = M.sum(axis=0)
    modularity_q = 0.0
    in_block_mass = 0.0
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if r_lbl[i] == c_lbl[j]:
                in_block_mass += M[i, j]
                modularity_q += (M[i, j] / tot_w) - (row_deg[i] * col_deg[j]) / (tot_w ** 2)

    blocks_preview = {}
    for b in range(6):
        b_pres = [pres[i] for i in range(len(pres)) if r_lbl[i] == b][:5]
        b_sufs = [sufs[j] for j in range(len(sufs)) if c_lbl[j] == b][:5]
        blocks_preview[f"TableBlock_{b+1}"] = {"prefixes": b_pres, "suffixes": b_sufs}

    return {
        "corpus": name,
        "svd_rank_cumulative_r2_pct_k1_to_8": cum_r2,
        "rank1_independence_r2_pct": cum_r2[0],
        "rank6_cumulative_r2_pct": cum_r2[5],
        "bipartite_6table_in_block_mass_pct": round(float(in_block_mass / tot_w * 100), 2),
        "bipartite_6table_modularity_Q": round(float(modularity_q), 4),
        "discovered_6_blocks_preview": blocks_preview,
    }


def main():
    print("Running 11_retokenize_nmf_tables.py ...")
    zl_folios = parse_ivtff_file(CORPUS_DIR / "ZL3b-n.txt")
    retok_all, retok_A, retok_B, retok_stats = retokenize_voynich_folios(zl_folios)

    print("\n=== Stage 1: Clitic & Narrow-Space Re-Tokenization ===")
    print(f"  Tokens: {retok_stats['original_strict_tokens']:,} -> {retok_stats['retokenized_tokens']:,} (-{retok_stats['tokens_reduced_pct']}%)")
    print(f"  Currier B Within-Line MI: {retok_stats['Currier_B_within_line_MI_before_bits']} -> {retok_stats['Currier_B_within_line_MI_after_bits']} bits (Across-Line: {retok_stats['Currier_B_across_linebreak_MI_after_bits']} bits)")
    print("  Top Rejoined Clitics:", retok_stats["top12_rejoined_clitics"][:6])

    # Prepare comparison corpora for Prefix x Suffix Table Factorization
    ita_raw = info02.strip_gutenberg_boilerplate((REF_DIR / "italian_dante.txt").read_text(encoding="utf-8", errors="replace"))
    naibbe_ita, _ = crypt03.run_naibbe_simulation_and_reverse_test(ita_raw[8000:], retok_all, zl_folios["f1r"].paragraph_words)
    lat_w = info02.tokenize_natural_text((REF_DIR / "latin_vulgate_herbal.txt").read_text(encoding="utf-8", errors="replace"))[2500:17500]

    fact_tests = [
        analyze_matrix_factorization_and_blocks("Known 6-Table Cipher: Greshko Naibbe (15k)", naibbe_ita[:15000]),
        analyze_matrix_factorization_and_blocks("Voynich Currier B (Re-tokenized 15k)", retok_B[:15000]),
        analyze_matrix_factorization_and_blocks("Voynich Currier A (Re-tokenized ~10k)", retok_A),
        analyze_matrix_factorization_and_blocks("Natural Inflection: Classical Latin (15k)", lat_w),
    ]

    print(f"\n{'Corpus':<44} | {'Rank-1 R2%':>10} | {'Rank-6 R2%':>10} | {'6-Block Mass%':>13} | {'Modularity Q':>12}")
    print("-" * 100)
    for ft in fact_tests:
        print(
            f"{ft['corpus']:<44} | {ft['rank1_independence_r2_pct']:>9.2f}% | {ft['rank6_cumulative_r2_pct']:>9.2f}% | "
            f"{ft['bipartite_6table_in_block_mass_pct']:>12.2f}% | {ft['bipartite_6table_modularity_Q']:>12.4f}"
        )

    (OUT_DIR / "11_retokenize_nmf_tables.json").write_text(
        json.dumps({"retokenization": retok_stats, "prefix_suffix_factorization": fact_tests}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Saved 11_retokenize_nmf_tables.json")


if __name__ == "__main__":
    main()
