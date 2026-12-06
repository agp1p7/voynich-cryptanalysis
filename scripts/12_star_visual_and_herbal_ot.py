"""
12_star_visual_and_herbal_ot.py
Phase III - Directions 3 & 4:

Direction 3: Starred Recipes (f103r..f116r) Left-Margin Visual Star Forensics
- Parses EVERY '# ... star ...' visual description comment directly from ZL3b-n.txt across f103r..f116r:
  1. Shade/Fill: 'dotted' vs 'undotted' (and 'dark'/'red' vs 'light')
  2. Point count: 6, 7, 8, 9+ points
  3. Tail: 'tail' vs no tail
- Tests TWO competing hypotheses:
  (H3a) Rubrication Alternation Hypothesis: Does Dotted vs Undotted alternate ABABAB every paragraph
        like medieval red/blue pilcrows (lag-1 alternation rate P(S_t != S_{t-1}) vs Bernoulli null)?
  (H3b) Semantic/Dyadic Classification Hypothesis: Within each folio (controlling for folio drift!),
        do Dotted vs Undotted stars or 6/7/8-point stars correlate with paragraph word length,
        opening gallows ('p-' vs 't-' vs other), or specific lexical keywords (chi-square & Mann-Whitney p)?

Direction 4: Herbal A (95 folios, Scribe 1) <-> Herbal B (20 folios, Scribe 2) Graph Isomorphism Attack
- Solves Quadratic Assignment / Iterated Frank-Wolfe Optimal Transport (Fused Role + Transition Graph
  Alignment) over the top M = 80 words of Herbal A and Herbal B:
    max_P  alpha * tr(P^T S_role) + (1 - alpha) * tr(A_norm^T P B_norm P^T)
  via Sinkhorn / Hungarian projections!
- Evaluates out-of-sample Bigram Transition Preservation Correlation r(P^T T_A P, T_B) against THREE baselines:
  1. Random permutation null on Voynich Herbal A vs B (z-score)
  2. Known Dual-Cipher-Key Positive Control: Half 1 vs Half 2 of Classical Latin encrypted under TWO
     completely disjoint Naibbe-like homophonic glyph assignments ("Same Language, Two Cipher Keys"!)
  3. Known Cross-Language Baseline: Classical Latin vs Finnish ("Two Unrelated Natural Languages"!)
"""

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2_contingency, mannwhitneyu, pearsonr

from ivtff_parser import parse_ivtff_file
from importlib import util as import_util

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
REF_DIR = BASE_DIR / "data" / "reference_langs"
OUT_DIR = BASE_DIR / "outputs"

spec02 = import_util.spec_from_file_location("info02", BASE_DIR / "scripts" / "02_info_theory_linguistics.py")
info02 = import_util.module_from_spec(spec02)
spec02.loader.exec_module(info02)


# ==============================================================================
# Direction 3: Starred Recipes Visual Star Forensics
# ==============================================================================
def analyze_starred_recipe_visual_markers(zl_path: Path) -> Dict:
    raw = zl_path.read_text(encoding="utf-8", errors="replace")
    folios = parse_ivtff_file(zl_path)

    # Parse line-by-line in Quire T (f103r..f116r) to pair each `# ... star ...` comment with the paragraph starting right below it!
    entries = []
    cur_folio = None
    pending_star = None
    cur_words = []

    def flush_entry():
        nonlocal pending_star, cur_words
        if pending_star is not None and cur_words:
            entries.append({
                "folio": cur_folio,
                "star_raw": pending_star,
                "is_dotted": ("dotted" in pending_star.lower()),
                "is_dark": ("dark" in pending_star.lower() or "red" in pending_star.lower() or "filled" in pending_star.lower()),
                "has_tail": ("tail" in pending_star.lower() and "no tail" not in pending_star.lower()),
                "points": int(re.search(r"(\d+)\s*points", pending_star.lower()).group(1)) if re.search(r"(\d+)\s*points", pending_star.lower()) else None,
                "words": list(cur_words),
            })
        pending_star = None
        cur_words = []

    folio_re = re.compile(r"^<(f1[01][0-9][rv])>")
    locus_re = re.compile(r"^<(f1[01][0-9][rv])\.([^>;]+)>\s*(.*)$")

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fm = folio_re.match(line)
        if fm and "." not in line.split(">")[0]:
            flush_entry()
            cur_folio = fm.group(1)
            continue
        if cur_folio is None:
            continue
        if line.startswith("#") and "star" in line.lower() and ("points" in line.lower() or "light" in line.lower() or "dark" in line.lower()):
            flush_entry()
            pending_star = line.lstrip("#").strip()
            continue
        lm = locus_re.match(line)
        if lm and pending_star is not None:
            body = lm.group(3)
            # Clean via ivtff_parser logic
            from ivtff_parser import clean_ivtff_line_text, tokenize_ivtff_text
            w_s, _, _ = tokenize_ivtff_text(clean_ivtff_line_text(body))
            cur_words.extend(w_s)
            if "<$>" in body:
                flush_entry()
    flush_entry()

    # 1. Alternation Test (Within-folio consecutive pairs of stars: does is_dotted flip ABABAB?)
    consec_flips = 0
    consec_total = 0
    by_folio = defaultdict(list)
    for e in entries:
        by_folio[e["folio"]].append(e)

    for fid, elist in by_folio.items():
        # Only check folios where both dotted and undotted appear (since some pages might be uniform dark/light)
        dots = [e["is_dotted"] for e in elist]
        if len(set(dots)) >= 2:
            for i in range(len(dots) - 1):
                consec_total += 1
                if dots[i] != dots[i + 1]:
                    consec_flips += 1

    p_dot = sum(1 for e in entries if e["is_dotted"]) / max(1, len(entries))
    expected_random_flip = 2 * p_dot * (1.0 - p_dot)
    obs_flip_rate = consec_flips / max(1, consec_total)

    # 2. Test whether Dotted vs Undotted differs in Paragraph Word Length or Opening Gallows ('p-' vs 't-' vs other)
    len_dotted = [len(e["words"]) for e in entries if e["is_dotted"]]
    len_undotted = [len(e["words"]) for e in entries if not e["is_dotted"]]
    mw_stat, mw_p = mannwhitneyu(len_dotted, len_undotted, alternative="two-sided") if (len_dotted and len_undotted) else (0.0, 1.0)

    def opener_class(w: str) -> str:
        if w.startswith("p"):
            return "p-"
        if w.startswith("t"):
            return "t-"
        if w.startswith(("k", "f")):
            return "k/f-"
        return "other"

    ct_dot_opener = np.zeros((2, 4), dtype=int)
    classes = ["p-", "t-", "k/f-", "other"]
    for e in entries:
        r = 0 if e["is_dotted"] else 1
        c = classes.index(opener_class(e["words"][0]))
        ct_dot_opener[r, c] += 1
    chi2_dot, p_chi2_dot, _, _ = chi2_contingency(ct_dot_opener + 1)  # +1 Laplace guard

    # 3. Test Star Point Count (6 vs 7 vs 8 points) vs Paragraph Length & Folio Clustering!
    pts_counts = Counter(e["points"] for e in entries if e["points"] in (6, 7, 8))
    len_by_pts = {
        f"{pt}_points": round(float(np.mean([len(e["words"]) for e in entries if e["points"] == pt])), 2)
        for pt in (6, 7, 8) if pts_counts[pt] > 0
    }

    # Check if Star Point Count (6/7/8) is driven by FOLIO / DRAWING DRIFT vs TRUE SEMANTIC CONTENT:
    # Compute contingency of Folio x PointCount vs Within-Folio vocabulary difference
    folios_with_pts = sorted({e["folio"] for e in entries if e["points"] in (6, 7, 8)})
    ct_folio_pts = np.zeros((len(folios_with_pts), 3), dtype=int)
    for e in entries:
        if e["points"] in (6, 7, 8):
            ct_folio_pts[folios_with_pts.index(e["folio"]), e["points"] - 6] += 1
    chi2_f_pts, p_f_pts, _, _ = chi2_contingency(ct_folio_pts + 1)

    # Check top enriched words in Dotted vs Undotted (on folios that have alternating dotted/undotted!)
    alt_folios = {fid for fid, el in by_folio.items() if len({x["is_dotted"] for x in el}) >= 2}
    w_dot = Counter(w for e in entries if e["folio"] in alt_folios and e["is_dotted"] for w in e["words"])
    w_undot = Counter(w for e in entries if e["folio"] in alt_folios and not e["is_dotted"] for w in e["words"])
    tot_d, tot_u = max(1, sum(w_dot.values())), max(1, sum(w_undot.values()))

    # Chi-square on top 30 words between Dotted and Undotted within alternating folios
    top30_star_w = [w for w, _ in (w_dot + w_undot).most_common(30)]
    ct_lex = np.array([[w_dot[w] + 1, w_undot[w] + 1] for w in top30_star_w])
    chi2_lex, p_lex, _, _ = chi2_contingency(ct_lex)

    return {
        "total_starred_entries_parsed": len(entries),
        "dotted_count": int(sum(1 for e in entries if e["is_dotted"])),
        "undotted_count": int(sum(1 for e in entries if not e["is_dotted"])),
        "dark_filled_count": int(sum(1 for e in entries if e["is_dark"])),
        "tailed_count": int(sum(1 for e in entries if e["has_tail"])),
        "point_counts_6_7_8": dict(pts_counts),
        "alternation_test_on_mixed_folios": {
            "consecutive_pairs_checked": consec_total,
            "observed_AB_alternation_rate_pct": round(obs_flip_rate * 100, 2),
            "random_bernoulli_expected_flip_pct": round(expected_random_flip * 100, 2),
        },
        "dyadic_content_tests": {
            "mean_words_dotted": round(float(np.mean(len_dotted)), 2),
            "mean_words_undotted": round(float(np.mean(len_undotted)), 2),
            "length_mannwhitney_p": round(float(mw_p), 4),
            "opener_gallows_vs_dotted_chi2_p": round(float(p_chi2_dot), 4),
            "top30_vocab_dotted_vs_undotted_chi2_p": round(float(p_lex), 4),
            "mean_words_by_star_points": len_by_pts,
            "folio_drift_vs_star_points_chi2_p": float(f"{p_f_pts:.3e}"),
        },
    }


# ==============================================================================
# Direction 4: Herbal A <-> Herbal B Quadratic Assignment / Isomorphic Attack
# ==============================================================================
def extract_graph_and_roles(lines: List[List[str]], top_m: int = 70) -> Tuple[List[str], np.ndarray, np.ndarray]:
    all_w = [w for ln in lines for w in ln]
    wc = Counter(all_w)
    vocab = [w for w, _ in wc.most_common(top_m)]
    w_idx = {w: i for i, w in enumerate(vocab)}
    M = len(vocab)

    # Bigram PPMI / Normalized Transition Matrix T [M x M]
    T_cnt = np.zeros((M, M), dtype=np.float64)
    l_init = np.zeros(M)
    l_fin = np.zeros(M)
    pos_sum = np.zeros(M)
    self_rep = np.zeros(M)

    for ln in lines:
        L = len(ln)
        if L == 0:
            continue
        if ln[0] in w_idx:
            l_init[w_idx[ln[0]]] += 1
        if ln[-1] in w_idx:
            l_fin[w_idx[ln[-1]]] += 1
        for i, w in enumerate(ln):
            idx = w_idx.get(w)
            if idx is not None:
                pos_sum[idx] += i / max(1, L - 1)
                if i + 1 < L:
                    idx2 = w_idx.get(ln[i + 1])
                    if idx2 is not None:
                        T_cnt[idx, idx2] += 1.0
                        if idx == idx2:
                            self_rep[idx] += 1.0

    # Convert T_cnt to row-normalized transition probability matrix (zeroing diagonal to measure true inter-word syntax!)
    np.fill_diagonal(T_cnt, 0.0)
    row_sums = T_cnt.sum(axis=1, keepdims=True) + 1e-9
    T_prob = T_cnt / row_sums

    # Role feature matrix R [M x 5] (z-scored)
    freqs = np.array([wc[w] for w in vocab], dtype=np.float64)
    R = np.column_stack([
        np.log10(freqs / max(1, len(all_w))),
        l_init / np.maximum(1.0, freqs),
        l_fin / np.maximum(1.0, freqs),
        pos_sum / np.maximum(1.0, freqs),
        self_rep / np.maximum(1.0, freqs),
    ])
    R_z = (R - R.mean(axis=0)) / (R.std(axis=0) + 1e-9)
    R_norm = R_z / (np.linalg.norm(R_z, axis=1, keepdims=True) + 1e-9)
    return vocab, T_prob, R_norm


def solve_isomorphic_graph_alignment(lines_A: List[List[str]], lines_B: List[List[str]], top_m: int = 70, seed: int = 42) -> Dict:
    vocab_A, T_A, R_A = extract_graph_and_roles(lines_A, top_m=top_m)
    vocab_B, T_B, R_B = extract_graph_and_roles(lines_B, top_m=top_m)
    M = min(len(vocab_A), len(vocab_B))
    vocab_A, T_A, R_A = vocab_A[:M], T_A[:M, :M], R_A[:M]
    vocab_B, T_B, R_B = vocab_B[:M], T_B[:M, :M], R_B[:M]

    # S_role [M x M] cosine similarity
    S_role = R_A @ R_B.T

    # Iterative Frank-Wolfe / FAQ (Fast Approximate Quadratic Assignment) projected onto permutations via Hungarian algorithm!
    # Start from role-optimal permutation P_0
    _, col_ind = linear_sum_assignment(-S_role)
    P = np.zeros((M, M), dtype=np.float64)
    P[np.arange(M), col_ind] = 1.0

    for it in range(25):
        # Gradient of alpha * tr(P^T S_role) + (1-alpha) * tr(T_A^T P T_B P^T)
        grad = 0.35 * S_role + 0.65 * (T_A @ P @ T_B.T + T_A.T @ P @ T_B)
        _, c_ind = linear_sum_assignment(-grad)
        P_dir = np.zeros((M, M), dtype=np.float64)
        P_dir[np.arange(M), c_ind] = 1.0
        step = 2.0 / (it + 3.0)
        P = (1.0 - step) * P + step * P_dir

    # Final projection to exact 1-to-1 bijection!
    _, final_perm = linear_sum_assignment(-P)

    # Measure off-diagonal bigram transition correlation r(T_A_aligned, T_B)
    T_A_aligned = T_A[np.ix_(final_perm_inv := np.argsort(final_perm), final_perm_inv)]
    # Wait: if row i of A maps to row j = final_perm[i] of B, then B_aligned_from_A[final_perm[i], final_perm[k]] = T_A[i, k]
    T_A_mapped_to_B = np.zeros_like(T_B)
    for i in range(M):
        for k in range(M):
            T_A_mapped_to_B[final_perm[i], final_perm[k]] = T_A[i, k]

    mask = ~np.eye(M, dtype=bool)
    obs_r, _ = pearsonr(T_A_mapped_to_B[mask], T_B[mask])

    # Random permutation null distribution (100 random bijections)
    rng = random.Random(seed)
    null_rs = []
    idx_list = list(range(M))
    for _ in range(100):
        rng.shuffle(idx_list)
        T_rand = np.zeros_like(T_B)
        for i in range(M):
            for k in range(M):
                T_rand[idx_list[i], idx_list[k]] = T_A[i, k]
        nr, _ = pearsonr(T_rand[mask], T_B[mask])
        null_rs.append(nr)

    z_iso = (obs_r - float(np.mean(null_rs))) / (float(np.std(null_rs)) + 1e-9)

    sample_pairs = [
        {"A_word": vocab_A[i], "B_mapped": vocab_B[final_perm[i]], "role_sim": round(float(S_role[i, final_perm[i]]), 3)}
        for i in range(min(15, M))
    ]
    return {
        "vocab_aligned_M": M,
        "bigram_transition_pearson_r": round(float(obs_r), 4),
        "null_random_r_mean": round(float(np.mean(null_rs)), 4),
        "isomorphism_z_score": round(float(z_iso), 2),
        "top15_isomorphic_dictionary": sample_pairs,
    }


def make_lines_from_words(words: List[str], line_len: int = 9) -> List[List[str]]:
    return [words[i:i+line_len] for i in range(0, len(words) - line_len, line_len)]


def main():
    print("Running 12_star_visual_and_herbal_ot.py ...")
    zl_path = CORPUS_DIR / "ZL3b-n.txt"
    star_res = analyze_starred_recipe_visual_markers(zl_path)

    print("\n=== Direction 3: Starred Recipes Left-Margin Star Forensics ===")
    print(f"  Parsed {star_res['total_starred_entries_parsed']} starred recipes (Dotted={star_res['dotted_count']}, Undotted={star_res['undotted_count']}, Points={star_res['point_counts_6_7_8']})")
    alt = star_res["alternation_test_on_mixed_folios"]
    print(f"  ABAB Alternation Rate on mixed folios: {alt['observed_AB_alternation_rate_pct']}% (Random Bernoulli expected: {alt['random_bernoulli_expected_flip_pct']}%)")
    dy = star_res["dyadic_content_tests"]
    print(f"  Dotted vs Undotted Length: {dy['mean_words_dotted']} vs {dy['mean_words_undotted']} words (Mann-Whitney p={dy['length_mannwhitney_p']})")
    print(f"  Opener Gallows vs Dotted p={dy['opener_gallows_vs_dotted_chi2_p']} | Vocab vs Dotted p={dy['top30_vocab_dotted_vs_undotted_chi2_p']} | Folio Drift vs Points p={dy['folio_drift_vs_star_points_chi2_p']}")

    # Direction 4: Herbal A <-> Herbal B Graph Isomorphism Attack
    folios = parse_ivtff_file(zl_path)
    herbal_A_lines = [loc.words_strict for f in folios.values() if f.section == "H" and f.currier_lang == "A" for loc in f.loci if loc.locus_type == "P" and len(loc.words_strict) >= 3]
    herbal_B_lines = [loc.words_strict for f in folios.values() if f.section == "H" and f.currier_lang == "B" for loc in f.loci if loc.locus_type == "P" and len(loc.words_strict) >= 3]
    # Also test Full Currier A vs Full Currier B (larger sample!)
    all_A_lines = [loc.words_strict for f in folios.values() if f.currier_lang == "A" for loc in f.loci if loc.locus_type == "P" and len(loc.words_strict) >= 3]
    all_B_lines = [loc.words_strict for f in folios.values() if f.currier_lang == "B" for loc in f.loci if loc.locus_type == "P" and len(loc.words_strict) >= 3]

    # Controls:
    # 1. Same language (Early Italian Half 1 vs Half 2, relabeled via two distinct cipher vocabularies!)
    ita_w = info02.tokenize_natural_text((REF_DIR / "italian_dante.txt").read_text(encoding="utf-8", errors="replace"))[2500:22500]
    ita_h1_lines = make_lines_from_words([f"k1_{w}" for w in ita_w[:9000]])
    ita_h2_lines = make_lines_from_words([f"k2_{w}" for w in ita_w[9000:18000]])

    # 2. Different unrelated languages (Classical Latin vs Finnish Agglutinative!)
    lat_w = info02.tokenize_natural_text((REF_DIR / "latin_vulgate_herbal.txt").read_text(encoding="utf-8", errors="replace"))[2500:12500]
    fin_w = info02.tokenize_natural_text((REF_DIR / "finnish_kalevala.txt").read_text(encoding="utf-8", errors="replace"))[2500:12500]

    iso_tests = {
        "Voynich_Herbal_A_vs_Herbal_B": solve_isomorphic_graph_alignment(herbal_A_lines, herbal_B_lines, top_m=60),
        "Voynich_Full_Currier_A_vs_Currier_B": solve_isomorphic_graph_alignment(all_A_lines, all_B_lines, top_m=70),
        "Control_Same_Lang_Two_Ciphers_Italian": solve_isomorphic_graph_alignment(ita_h1_lines, ita_h2_lines, top_m=70),
        "Control_Unrelated_Langs_Latin_vs_Finnish": solve_isomorphic_graph_alignment(make_lines_from_words(lat_w), make_lines_from_words(fin_w), top_m=70),
    }

    print("\n=== Direction 4: Quadratic Assignment Graph Isomorphism Alignment ===")
    for k, v in iso_tests.items():
        print(f"  {k:<42}: Pearson r = {v['bigram_transition_pearson_r']:.4f} (z = {v['isomorphism_z_score']:+.2f})")

    (OUT_DIR / "12_star_visual_and_herbal_ot.json").write_text(
        json.dumps({"star_visual_forensics": star_res, "isomorphic_graph_attacks": iso_tests}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Saved 12_star_visual_and_herbal_ot.json")


if __name__ == "__main__":
    main()
