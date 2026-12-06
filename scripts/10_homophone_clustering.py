"""
10_homophone_clustering.py
Phase III - Direction 1:
Distributional & Positional Homophone Equivalence Clustering Attack.

Hypothesis tested:
If a text is encrypted by a multi-table verbose homophonic cipher (like Greshko's 2025 Naibbe cipher),
raw surface 3-gram and 4-gram phrase repetitions collapse near zero because each underlying word/chunk
is scattered across multiple homophonic surface tokens. HOWEVER, homophones encoding the SAME underlying
unit share identical distributional contexts (left/right neighbor transitions + line/paragraph positions).
Therefore, clustering surface words into K distributional equivalence classes ("Super-Tokens") should
recover excess 3-gram and 4-gram repeated formulas SIGNIFICANTLY above a frequency-matched random
word-to-cluster partition control!

Validation & Attack Pipeline:
1. Positive Cipher Control: Vanilla Naibbe (2025) ciphertext of Dante's Early Italian (15,000 tokens).
2. Negative Stochastic Control: Timm-Schinner (2020) Self-Citation pseudo-text (15,000 tokens).
3. Target 1: Voynich Currier B Running Prose (15,000 tokens).
4. Target 2: Voynich Starred Recipes Section (f103r..f116r, ~10,800 tokens).

For each corpus, maps vocabulary into K = 200 Super-Tokens via SVD Distributional + Positional KMeans,
and compares non-trivial 3-supergram and 4-supergram repetition counts against 30 frequency-matched
random vocabulary partitions (exact z-score of structural formula recovery!).
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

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


def build_distributional_clusters(words: List[str], n_clusters: int = 200, min_freq: int = 3, seed: int = 42) -> Tuple[Dict[str, int], Dict[int, List[str]]]:
    """
    Clusters words appearing >= min_freq times into `n_clusters` distributional equivalence classes
    using PPMI left/right context matrices + word positional tendencies (SVD + KMeans).
    Rare words (< min_freq) are assigned to the cluster of their closest affix/character neighbor
    or frequency-tail bucket so every token receives a deterministic cluster ID in 0..n_clusters-1.
    """
    wc = Counter(words)
    frequent_vocab = [w for w, c in wc.most_common() if c >= min_freq]
    if len(frequent_vocab) <= n_clusters:
        n_clusters = max(20, len(frequent_vocab) // 2)

    w_to_idx = {w: i for i, w in enumerate(frequent_vocab)}
    V = len(frequent_vocab)
    ctx_top = frequent_vocab[:min(150, V)]
    c_to_idx = {w: i for i, w in enumerate(ctx_top)}
    C = len(ctx_top)

    # Left context counts [V, C] and Right context counts [V, C]
    left_mat = np.zeros((V, C), dtype=np.float64)
    right_mat = np.zeros((V, C), dtype=np.float64)

    for i in range(len(words)):
        wi = w_to_idx.get(words[i])
        if wi is None:
            continue
        if i > 0:
            li = c_to_idx.get(words[i - 1])
            if li is not None:
                left_mat[wi, li] += 1.0
        if i + 1 < len(words):
            ri = c_to_idx.get(words[i + 1])
            if ri is not None:
                right_mat[wi, ri] += 1.0

    def to_ppmi(M: np.ndarray) -> np.ndarray:
        tot = M.sum()
        if tot == 0:
            return M
        P_ij = M / tot
        P_i = P_ij.sum(axis=1, keepdims=True) + 1e-12
        P_j = P_ij.sum(axis=0, keepdims=True) + 1e-12
        ratio = P_ij / (P_i @ P_j)
        with np.errstate(divide="ignore"):
            pmi = np.where(ratio > 1.0, np.log2(np.maximum(1.0, ratio)), 0.0)
        return pmi

    feat_mat = np.hstack([to_ppmi(left_mat), to_ppmi(right_mat)])
    n_comp = min(28, feat_mat.shape[1] - 1, V - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    emb = normalize(svd.fit_transform(feat_mat))

    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(emb)

    word_to_cluster = {w: int(lbl) for w, lbl in zip(frequent_vocab, labels)}

    # Assign rare words (< min_freq) by suffix/prefix signature match to frequent words
    suffix_to_cluster = {}
    for w in reversed(frequent_vocab):  # lower-frequency members first, overwritten by higher if desired or majority
        suf = w[-3:] if len(w) >= 3 else w
        suffix_to_cluster.setdefault(suf, word_to_cluster[w])

    for w in wc:
        if w not in word_to_cluster:
            suf = w[-3:] if len(w) >= 3 else w
            word_to_cluster[w] = suffix_to_cluster.get(suf, hash(w) % n_clusters)

    cluster_members = defaultdict(list)
    for w, _ in wc.most_common():
        cluster_members[word_to_cluster[w]].append(w)

    return word_to_cluster, cluster_members


def count_nontrivial_super_ngrams(seq: List[int]) -> Tuple[int, int, List[Tuple[Tuple[int, ...], int]]]:
    """Counts repeated 3-grams (at least 2 distinct IDs) and 4-grams (at least 3 distinct IDs) with count >= 2 & >= 3."""
    ng3 = Counter(tuple(seq[i:i+3]) for i in range(len(seq) - 2))
    ng4 = Counter(tuple(seq[i:i+4]) for i in range(len(seq) - 3))
    rep3 = sum(1 for k, v in ng3.items() if v >= 3 and len(set(k)) >= 3)
    rep4 = sum(1 for k, v in ng4.items() if v >= 2 and len(set(k)) >= 3)
    top4 = [(k, v) for k, v in ng4.most_common(15) if v >= 2 and len(set(k)) >= 3][:8]
    return rep3, rep4, top4


def evaluate_homophone_folding(name: str, words: List[str], n_clusters: int = 200, n_null: int = 25) -> Dict:
    # Raw surface repeated 4-grams
    raw_ng4 = Counter(tuple(words[i:i+4]) for i in range(len(words) - 3))
    raw_rep4 = sum(1 for k, v in raw_ng4.items() if v >= 2 and len(set(k)) >= 3)

    w2c, c_members = build_distributional_clusters(words, n_clusters=n_clusters)
    folded_seq = [w2c[w] for w in words]
    obs_rep3, obs_rep4, top4 = count_nontrivial_super_ngrams(folded_seq)

    # Crucial Control: Frequency-Matched Random Permutations!
    # Permute cluster assignments among words of similar frequency rank (sliding blocks of 25 words sorted by freq)
    # Why? Because cluster frequency skew alone increases n-gram collisions! Permuting labels WITHIN frequency bands
    # preserves the EXACT marginal cluster frequency distribution while destroying true homophone equivalence!
    wc = Counter(words)
    ranked_words = [w for w, _ in wc.most_common()]
    ranked_labels = [w2c[w] for w in ranked_words]

    rng = random.Random(2026)
    null_rep3_list, null_rep4_list = [], []
    band = 30
    for _ in range(n_null):
        perm_labels = list(ranked_labels)
        for start in range(0, len(perm_labels), band):
            chunk = perm_labels[start:start + band]
            rng.shuffle(chunk)
            perm_labels[start:start + band] = chunk
        perm_map = dict(zip(ranked_words, perm_labels))
        p_seq = [perm_map[w] for w in words]
        r3, r4, _ = count_nontrivial_super_ngrams(p_seq)
        null_rep3_list.append(r3)
        null_rep4_list.append(r4)

    mu3, sd3 = float(np.mean(null_rep3_list)), float(np.std(null_rep3_list)) + 1e-9
    mu4, sd4 = float(np.mean(null_rep4_list)), float(np.std(null_rep4_list)) + 1e-9
    z3 = (obs_rep3 - mu3) / sd3
    z4 = (obs_rep4 - mu4) / sd4

    decoded_top4 = []
    for k_tup, cnt in top4:
        rep_words = ["/".join(c_members[cid][:2]) for cid in k_tup]
        decoded_top4.append({"super_4gram": " -> ".join(rep_words), "count": cnt})

    return {
        "corpus": name,
        "token_count": len(words),
        "raw_surface_rep4_ge2": raw_rep4,
        "folded_rep3_ge3": obs_rep3,
        "null_freq_matched_rep3_mean": round(mu3, 2),
        "folded_rep3_zscore": round(z3, 2),
        "folded_rep4_ge2": obs_rep4,
        "null_freq_matched_rep4_mean": round(mu4, 2),
        "folded_rep4_zscore": round(z4, 2),
        "sample_homophone_clusters": {f"Cluster_{cid}": mem[:6] for cid, mem in list(c_members.items())[:8]},
        "top_recovered_super_4grams": decoded_top4,
    }


def main():
    print("Running 10_homophone_clustering.py ...")
    zl_folios = parse_ivtff_file(CORPUS_DIR / "ZL3b-n.txt")
    vms_all = [w for f in zl_folios.values() for w in f.paragraph_words]
    currier_b = [w for f in zl_folios.values() if f.currier_lang == "B" for w in f.paragraph_words][:15000]
    starred_recipes = [w for f in zl_folios.values() if f.section == "S" for w in f.paragraph_words]

    ita_raw = info02.strip_gutenberg_boilerplate((REF_DIR / "italian_dante.txt").read_text(encoding="utf-8", errors="replace"))
    naibbe_ita, _ = crypt03.run_naibbe_simulation_and_reverse_test(ita_raw[8000:], vms_all, zl_folios["f1r"].paragraph_words)
    timm_self = crypt03.generate_timm_schinner_self_citation(zl_folios["f1r"].paragraph_words, 15000)

    tests = [
        evaluate_homophone_folding("Positive Control: Naibbe Cipher (Italian 15k)", naibbe_ita[:15000], n_clusters=200),
        evaluate_homophone_folding("Negative Control: Timm-Schinner Self-Citation (15k)", timm_self[:15000], n_clusters=200),
        evaluate_homophone_folding("Voynich Currier B Prose (15k)", currier_b, n_clusters=200),
        evaluate_homophone_folding("Voynich Starred Recipes (f103r-f116r, ~10.8k)", starred_recipes, n_clusters=160),
    ]

    print(f"\n{'Corpus':<48} | {'Raw4':>4} | {'Fold3':>5} | {'Null3':>6} | {'z3':>6} | {'Fold4':>5} | {'Null4':>6} | {'z4':>6}")
    print("-" * 106)
    for t in tests:
        print(
            f"{t['corpus']:<48} | {t['raw_surface_rep4_ge2']:>4} | {t['folded_rep3_ge3']:>5} | "
            f"{t['null_freq_matched_rep3_mean']:>6.1f} | {t['folded_rep3_zscore']:>+6.2f} | "
            f"{t['folded_rep4_ge2']:>5} | {t['null_freq_matched_rep4_mean']:>6.1f} | {t['folded_rep4_zscore']:>+6.2f}"
        )

    (OUT_DIR / "10_homophone_clustering.json").write_text(
        json.dumps({"homophone_folding_tests": tests}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved 10_homophone_clustering.json")


if __name__ == "__main__":
    main()
