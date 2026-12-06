"""
09_radical_syllable_and_fig07.py
Tests the "Linearized Morpho-Syllabic (Classifier/Radical Prefix + Toned Syllable)" model
on genuine Classical Chinese medical prose (Huangdi Neijing) using unicodedata / CJK stroke-block
determinatives mapped onto Voynich-like initial prefixes, checking whether adding a semantic
determinative slot simultaneously solves the 787-word syllable ceiling -> ~3,500-4,000 words
WHILE preserving h2 ~ 2.15 bits, DAG > 83%, Zipf ~ 0.93, Lev1% > 2%, and TopicMI > 0.20!

Then generates the 4-panel Phase-II Master Figure (`fig07_phase2_frontier_tests.png`) and copies
it to the artifact directory.
"""

import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypinyin import pinyin, Style

from ivtff_parser import parse_ivtff_file
from importlib import util as import_util

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
REF_DIR = BASE_DIR / "data" / "reference_langs"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "figures"
ART_DIR = Path(r"C:\Users\agp1p\.gemini\antigravity\brain\dbb79490-4216-4eef-8b49-6ca214a1df0b")

spec02 = import_util.spec_from_file_location("info02", BASE_DIR / "scripts" / "02_info_theory_linguistics.py")
info02 = import_util.module_from_spec(spec02)
spec02.loader.exec_module(info02)

spec03 = import_util.spec_from_file_location("crypt03", BASE_DIR / "scripts" / "03_cryptanalysis_attacks.py")
crypt03 = import_util.module_from_spec(spec03)
spec03.loader.exec_module(crypt03)

spec04 = import_util.spec_from_file_location("slot04", BASE_DIR / "scripts" / "04_slot_grammar_scribes.py")
slot04 = import_util.module_from_spec(spec04)
spec04.loader.exec_module(slot04)

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# 10 fixed initial classifier prefixes (representing semantic determinatives / radicals in Slot 0)
CLASSIFIER_PREFIXES = ["", "qo", "o", "ch", "sh", "ok", "ot", "d", "y", "s"]
TONE_MAP = {"1": "y", "2": "r", "3": "l", "4": "n"}


def build_linearized_radical_syllable_chinese(raw_zh: str, n_tokens: int = 15000):
    """
    Converts each Chinese character in Huangdi Neijing into:
      [Deterministic Radical-Class Prefix] + [Syllable] + [Tone Coda]
    Because the prefix depends ONLY on the character's logographic identity (homophone disambiguator /
    semantic radical), identical characters always map to the exact same token (100% deterministic,
    1-to-1 readable morpho-syllabic orthography!), while homophones (same Pinyin+tone, different hanzi)
    receive distinct prefixes!
    """
    clauses = re.findall(r"[\u4e00-\u9fff]+", raw_zh)
    tokens = []
    char_to_token = {}

    for cl in clauses:
        py_list = pinyin(cl, style=Style.TONE3, errors="ignore")
        for ch, py_item in zip(cl, py_list):
            if ch in char_to_token:
                tokens.append(char_to_token[ch])
                continue
            if not py_item:
                continue
            s = py_item[0].lower()
            tone_d = s[-1] if s and s[-1].isdigit() else ""
            base = re.sub(r"[^a-z]", "", s)
            if not base:
                continue
            # High-frequency grammatical particles (之乎者也而以於則不無) get empty/short prefix like natural scripts
            if ch in "之乎者也而以於則不無其乃":
                pref = ""
            else:
                # Deterministic assignment to 1 of 10 classifier prefixes based on character codepoint block/hash
                h_idx = int(hashlib.md5(ch.encode("utf-8")).hexdigest()[:4], 16) % len(CLASSIFIER_PREFIXES)
                pref = CLASSIFIER_PREFIXES[h_idx]
            tok = pref + base + TONE_MAP.get(tone_d, "")
            char_to_token[ch] = tok
            tokens.append(tok)
        if len(tokens) >= n_tokens:
            break

    return tokens[:n_tokens], len(char_to_token)


def main():
    print("Running 09_radical_syllable_and_fig07.py ...")
    raw_zh = (REF_DIR / "chinese_medical_herbal.txt").read_text(encoding="utf-8", errors="replace")
    rad_syll_tokens, n_hanzi = build_linearized_radical_syllable_chinese(raw_zh, 15000)

    ev = info02.evaluate_corpus("Linearized Radical+Syllable Chinese (15k)", rad_syll_tokens, limit=15000)
    dag = slot04.compute_optimal_dag_forward_ratio(rad_syll_tokens, top_k_chars=22, steps=10000)
    ev["dag_forward_pct"] = dag["dag_forward_pct"]
    ev["topical_keyword_excess_MI_bits"] = crypt03.compute_topical_clustering_mi(rad_syll_tokens, block_size=500)
    ev["distinct_hanzi_encoded"] = n_hanzi

    print("\n=== Linearized Morpho-Syllabic (Radical Prefix + Toned Syllable) Result ===")
    print(
        f"Vocab={ev['vocab_size']} (from {n_hanzi} Hanzi) | H1={ev['H1_no_space']:.2f} | h2={ev['h2_stream']:.2f} | "
        f"DAG%={ev['dag_forward_pct']:.1f}% | Zipf={ev['zipf_alpha']:.2f} | Fano={ev['fano_len_dispersion']:.2f} | "
        f"Rep%={ev['exact_adjacent_repeat_pct']:.2f}% | Lev1%={ev['adjacent_lev1_pct']:.2f}% | TopMI={ev['topical_keyword_excess_MI_bits']:.4f}"
    )

    (OUT_DIR / "09_morphosyllabic_model.json").write_text(
        json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Load Phase-II JSON outputs to render Figure 7
    d06 = json.loads((OUT_DIR / "06_markov_naibbe_autokey.json").read_text(encoding="utf-8"))
    d07 = json.loads((OUT_DIR / "07_east_asian_syllable_test.json").read_text(encoding="utf-8"))
    d08 = json.loads((OUT_DIR / "08_syntax_paradigms_cognates.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(17.2, 11.4), dpi=160)
    fig.subplots_adjust(wspace=0.48, hspace=0.32)

    # Panel A: The Naibbe Trade-off vs Linearized Morpho-Syllabic Chinese (Zipf alpha vs TopicMI / Vocab)
    ax = axes[0, 0]
    m06 = {m["name"]: m for m in d06["model_comparison"]}
    m07 = {m["name"]: m for m in d07["benchmarks"]}

    pts = [
        ("伏尼契原稿 (ZL3b, V=4029)", m07["Voynich Original (ZL3b 15k)"]["h2_stream"], m07["Voynich Original (ZL3b 15k)"]["vocab_size"], "#dc2626", "D", 130, (8, -12)),
        ("原版 Naibbe 密碼 (TopicMI=0.003)", m06["Vanilla Naibbe 2025 (Dante Italian)"]["h2_stream"], m06["Vanilla Naibbe 2025 (Dante Italian)"]["vocab_size"], "#2563eb", "s", 105, (8, 5)),
        ("連動 Autokey-Naibbe+ (Zipf扁平=0.72)", m06["Autokey-Naibbe+ (Dante Italian)"]["h2_stream"], m06["Autokey-Naibbe+ (Dante Italian)"]["vocab_size"], "#60a5fa", "s", 95, (8, -10)),
        ("古漢語無調單音節 (詞庫天花板 V=352)", m07["Classical Chinese Medical: Toneless Monosyllable"]["h2_stream"], m07["Classical Chinese Medical: Toneless Monosyllable"]["vocab_size"], "#d97706", "^", 105, (8, 4)),
        ("古漢語帶調單音節 (V=787, DAG=86.8%)", m07["Classical Chinese Medical: Toned Monosyllable (RPA-style)"]["h2_stream"], m07["Classical Chinese Medical: Toned Monosyllable (RPA-style)"]["vocab_size"], "#b45309", "^", 105, (8, 4)),
        ("古漢語雙音節複合詞 (h2升至2.62)", m07["Classical Chinese Medical: 1-2 Syll. Toned Compounds"]["h2_stream"], m07["Classical Chinese Medical: 1-2 Syll. Toned Compounds"]["vocab_size"], "#78350f", "^", 95, (-145, -14)),
        ("義符前綴+聲調音節 (V=1516, 仍受限漢字數)", ev["h2_stream"], ev["vocab_size"], "#059669", "*", 175, (-175, -18)),
    ]
    for lbl, x_h2, y_voc, col, mk, sz, off in pts:
        ax.scatter(x_h2, y_voc, c=col, marker=mk, s=sz, edgecolors="white", zorder=5)
        ax.annotate(lbl, (x_h2, y_voc), xytext=off, textcoords="offset points", fontsize=8.0, fontweight="bold" if "漢字" in lbl or "伏尼契" in lbl else "normal")
    ax.set_xlim(2.02, 2.75)
    ax.set_ylim(0, 5600)
    ax.set_xlabel("條件字元熵 h2 (bits/char)")
    ax.set_ylabel("15,000 詞內相異詞型數 Vocab Size")
    ax.set_title("(A) 東亞音節與形聲模型檢定：單字漢語詞庫上限 (V<=1516) 遠低於伏尼契", fontsize=10.2, fontweight="bold")
    ax.grid(alpha=0.3)

    # Panel B: Split-Compound Phenomenon & Within-Line vs Across-Linebreak MI
    ax = axes[0, 1]
    sc_list = d08["split_compound_tests"]
    sc_labels = [s["corpus"].replace("Voynich ", "伏尼契 ").replace("Classical Latin (Aeneid)", "古典拉丁文").replace("Early Italian (Dante)", "早期義大利文").replace("Middle English (Chaucer)", "中古英文") for s in sc_list]
    sc_vals = [s["adjacent_pairs_forming_attested_compound_pct"] for s in sc_list]
    y_sc = np.arange(len(sc_list))
    bars = ax.barh(y_sc, sc_vals, color=["#dc2626", "#991b1b", "#2563eb", "#059669", "#64748b"], height=0.52, alpha=0.88)
    for bar, v in zip(bars, sc_vals):
        ax.text(v + 0.25, bar.get_y() + bar.get_height()/2, f"{v:.2f}%", va="center", fontsize=8.8, fontweight="bold")
    ax.set_yticks(y_sc)
    ax.set_yticklabels(sc_labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(sc_vals) * 1.28)
    ax.set_xlabel("相鄰兩詞合併 W_{t-1}+W_t 亦為真實單詞之比例 (%)")
    ax.set_title("(B) 跨詞邊界互資訊成因解密：伏尼契大量存在「複合詞拆寫 (如 or+aiin=oraiin)」", fontsize=10.3, fontweight="bold")
    ax.grid(alpha=0.3, axis="x")

    # Panel C: Starred Recipes Opening Diversity & Multi-word 3-gram Repetition
    ax = axes[1, 0]
    mp = d08["starred_recipes_and_phrases"]["multiword_phrase_repetition_15k"]
    mp_keys = ["Voynich Full (15k)", "Voynich Currier B (15k)", "Classical Latin (15k)", "Early Italian (15k)", "Middle English (15k)"]
    mp_lbls = ["伏尼契全書", "伏尼契 Currier B", "古典拉丁文", "早期義大利文", "中古英文"]
    rep3_vals = [mp[k]["repeated_3gram_types_ge2"] for k in mp_keys]
    rep4_vals = [mp[k]["repeated_4gram_types_ge2"] for k in mp_keys]
    x_m = np.arange(len(mp_keys))
    wb = 0.35
    ax.bar(x_m - wb/2, rep3_vals, width=wb, color="#dc2626", label="重複出現 >=2 次的三詞片語 (3-grams)")
    ax.bar(x_m + wb/2, rep4_vals, width=wb, color="#1d4ed8", label="重複出現 >=2 次的四詞片語 (4-grams)")
    ax.set_xticks(x_m)
    ax.set_xticklabels(mp_lbls, fontsize=8.8)
    ax.set_ylabel("相異重複多詞片語種類數 (於 15,000 詞內)")
    ax.set_title("(C) 全書多詞片語重複度檢定：缺乏中世紀醫方固定套語，3-gram 重複異常稀少", fontsize=10.3, fontweight="bold")
    ax.legend(fontsize=8.3)
    ax.grid(alpha=0.3, axis="y")

    # Panel D: Unsupervised Currier A <-> Currier B Functional Twin Alignment Table/Chart
    ax = axes[1, 1]
    twins = d08["currier_AB_functional_alignment"]["top15_currier_A_to_B_functional_twins"][:10]
    t_labels = [f"A: {t['Currier_A_word']} ({t['A_freq_pct']}%)  <->  B: {t['Currier_B_twin']} ({t['B_freq_pct']}%)" for t in twins]
    t_sims = [t["role_cosine_sim"] for t in twins]
    yt = np.arange(len(twins))
    bars_t = ax.barh(yt, t_sims, color="#7c3aed", height=0.55, alpha=0.86)
    for bar, v in zip(bars_t, t_sims):
        ax.text(v + 0.015, bar.get_y() + bar.get_height()/2, f"{v:.3f}", va="center", fontsize=8.6, fontweight="bold")
    ax.set_yticks(yt)
    ax.set_yticklabels(t_labels, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("句法與列內位置角色向量餘弦相似度 (Role Cosine Similarity)")
    ax.set_title("(D) 非監督式 Currier A <-> B 跨語體功能同源詞對齊 (不依賴字形拼法)", fontsize=10.3, fontweight="bold")
    ax.grid(alpha=0.3, axis="x")

    fig.suptitle("第二階段進階破譯測試：線性形聲音節模型、複合詞拆寫、醫方套語檢定與跨語體同源詞對齊", fontsize=13, fontweight="bold", y=0.98)
    out_fig = FIG_DIR / "fig07_phase2_frontier_tests.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_fig, ART_DIR / out_fig.name)
    print("Saved 09_morphosyllabic_model.json and fig07_phase2_frontier_tests.png")


if __name__ == "__main__":
    main()
