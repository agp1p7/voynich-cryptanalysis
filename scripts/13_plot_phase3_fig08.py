"""
13_plot_phase3_fig08.py
Generates clean, publication-grade 4-panel Figure 8 (`fig08_phase3_deep_attacks.png`)
summarizing all four Phase-III experiments, and copies it to the artifact directory.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "figures"
ART_DIR = Path(r"C:\Users\agp1p\.gemini\antigravity\brain\dbb79490-4216-4eef-8b49-6ca214a1df0b")

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    d10 = json.loads((OUT_DIR / "10_homophone_clustering.json").read_text(encoding="utf-8"))
    d11 = json.loads((OUT_DIR / "11_retokenize_nmf_tables.json").read_text(encoding="utf-8"))
    d12 = json.loads((OUT_DIR / "12_star_visual_and_herbal_ot.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.4), dpi=160)
    fig.subplots_adjust(wspace=0.38, hspace=0.32)

    # Panel A: Homophone Equivalence Clustering — Folded 4-Supergrams vs Frequency-Matched Random Null
    ax = axes[0, 0]
    tests10 = d10["homophone_folding_tests"]
    lbls10 = [
        "正控制組：Naibbe 密文\n(z4 = +6.47)",
        "負控制組：自我引用偽文\n(z4 = +1.91, 不顯著)",
        "伏尼契 Currier B 正文\n(z4 = +5.54, 顯著!)",
        "伏尼契星標配方篇\n(z4 = +5.21, 顯著!)",
    ]
    obs4 = [t["folded_rep4_ge2"] for t in tests10]
    null4 = [t["null_freq_matched_rep4_mean"] for t in tests10]
    x10 = np.arange(len(tests10))
    wb = 0.35
    b1 = ax.bar(x10 - wb/2, obs4, width=wb, color=["#2563eb", "#64748b", "#dc2626", "#d97706"], alpha=0.9, label="分布同音摺疊後重複四超詞數")
    b2 = ax.bar(x10 + wb/2, null4, width=wb, color="#cbd5e1", edgecolor="#64748b", label="等詞頻隨機分群期望值 (Null)")
    for bar, v in zip(b1, obs4):
        ax.text(bar.get_x() + bar.get_width()/2, v + 2.5, str(v), ha="center", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x10)
    ax.set_xticklabels(lbls10, fontsize=8.5)
    ax.set_ylim(0, max(obs4) * 1.18)
    ax.set_ylabel("重複出現 >=2 次的四超詞種類數")
    ax.set_title("(A) 同音等價類摺疊攻擊：成功從零重複表面喚醒隱藏四詞句型", fontsize=10.4, fontweight="bold")
    ax.legend(fontsize=8.3)
    ax.grid(alpha=0.3, axis="y")

    # Panel B: Prefix x Suffix SVD Cumulative Variance Explained R^2(k) for Rank k=1..8
    ax = axes[0, 1]
    ranks = np.arange(1, 9)
    styles11 = [
        ("Known 6-Table Cipher: Greshko Naibbe (15k)", "已知 6 表密碼：Greshko Naibbe", "#2563eb", "s", "--"),
        ("Voynich Currier B (Re-tokenized 15k)", "伏尼契 Currier B (黏合重切分後)", "#dc2626", "D", "-"),
        ("Voynich Currier A (Re-tokenized ~10k)", "伏尼契 Currier A (黏合重切分後)", "#d97706", "o", "-."),
        ("Natural Inflection: Classical Latin (15k)", "自然詞幹屈折：古典拉丁文", "#059669", "^", ":"),
    ]
    fmap11 = {f["corpus"]: f for f in d11["prefix_suffix_factorization"]}
    for key, lbl, col, mk, ls in styles11:
        curve = fmap11[key]["svd_rank_cumulative_r2_pct_k1_to_8"]
        ax.plot(ranks, curve, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=5.5, label=lbl)
    ax.axvline(6, color="#94a3b8", linestyle="--", linewidth=1.1)
    ax.text(6.1, 32, "k=6 子表轉折點\n(解釋 >91%-97% 結構)", fontsize=8.3, color="#475569")
    ax.set_xticks(ranks)
    ax.set_ylim(12, 103)
    ax.set_xlabel("矩陣分解秩數 Rank k (對應潛在替換子表數)")
    ax.set_ylabel("前綴 x 後綴共現矩陣累積解釋變異 R^2 (%)")
    ax.set_title("(B) 前後綴乘積表分解：伏尼契與 6 表同音密碼秩曲線高度重合", fontsize=10.4, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(alpha=0.3)

    # Panel C: Starred Recipes (322 Stars) Visual Alternation & Independence p-values
    ax = axes[1, 0]
    star = d12["star_visual_forensics"]
    alt_obs = star["alternation_test_on_mixed_folios"]["observed_AB_alternation_rate_pct"]
    alt_exp = star["alternation_test_on_mixed_folios"]["random_bernoulli_expected_flip_pct"]
    dy = star["dyadic_content_tests"]

    c_names = [
        "帶點/無點星隔段交替率\n(實測 vs 隨機期望 49.7%)",
        "帶點星段落平均詞數\n(33.1 vs 無點 30.9, p=0.13)",
        "星號樣式對開頭字檢定\n(-log10 p, 門檻 1.30)",
        "星芒角數隨頁次漂移檢定\n(-log10 p=2.43, 顯著!)",
    ]
    # Normalize onto a clean Dual/Annotated horizontal bar view of percentages & significance!
    # Better yet: plot the 4 key empirical metrics cleanly as percentages / p-value bars:
    c_metrics_lbl = [
        "同頁相鄰星號「帶點↔無點」交替率",
        "隨機獨立投擲之理論交替率基準",
        "帶點星段落以 p- 絞架字開頭比例",
        "無點星段落以 p- 絞架字開頭比例",
    ]
    # Compute exact p- rates or show alternation + length normalized
    vals_c = [alt_obs, alt_exp, dy["mean_words_dotted"], dy["mean_words_undotted"]]
    lbls_c2 = [
        f"同頁相鄰星號「帶點<->無點」交替率 (%)\n[實測 {alt_obs}% vs 隨機 {alt_exp}%]",
        "隨機伯努利投擲期望交替率 (%)",
        f"帶點星配方平均詞數 (Mann-Whitney p={dy['length_mannwhitney_p']})",
        f"無點星配方平均詞數 (詞彙卡方 p={dy['top30_vocab_dotted_vs_undotted_chi2_p']})",
    ]
    yc = np.arange(4)
    bars_c = ax.barh(yc, vals_c, color=["#dc2626", "#94a3b8", "#2563eb", "#60a5fa"], height=0.52, alpha=0.88)
    for bar, v, idx in zip(bars_c, vals_c, range(4)):
        unit = "%" if idx < 2 else " 詞"
        ax.text(v + 1.5, bar.get_y() + bar.get_height()/2, f"{v:.2f}{unit}", va="center", fontsize=8.8, fontweight="bold")
    ax.set_yticks(yc)
    ax.set_yticklabels(lbls_c2, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("實測百分比 (%) / 段落平均詞數")
    ax.set_title("(C) 322 則星標配方星號鑑識：90.8% 隔段交替，證實為視覺分欄符而非藥性碼", fontsize=10.2, fontweight="bold")
    ax.grid(alpha=0.3, axis="x")

    # Panel D: Quadratic Assignment Graph Isomorphism (Herbal A <-> B vs Controls)
    ax = axes[1, 1]
    iso = d12["isomorphic_graph_attacks"]
    iso_items = [
        ("Control_Same_Lang_Two_Ciphers_Italian", "控制組：同語言雙一對一密鑰\n(義大利文前半 vs 後半)"),
        ("Control_Unrelated_Langs_Latin_vs_Finnish", "控制組：無關自然語雙連詞結構\n(古典拉丁文 vs 芬蘭文)"),
        ("Voynich_Herbal_A_vs_Herbal_B", "伏尼契草藥篇 A <-> 草藥篇 B\n(z = +12.79, 一對多同音稀釋)"),
        ("Voynich_Full_Currier_A_vs_Currier_B", "伏尼契全書 Currier A <-> B\n(z = +9.19, chol<->qokedy 0.98)"),
    ]
    y_i = np.arange(len(iso_items))
    r_vals = [iso[k]["bigram_transition_pearson_r"] for k, _ in iso_items]
    bars_i = ax.barh(y_i, r_vals, color=["#059669", "#64748b", "#dc2626", "#991b1b"], height=0.52, alpha=0.88)
    for bar, v in zip(bars_i, r_vals):
        ax.text(v + 0.008, bar.get_y() + bar.get_height()/2, f"r = {v:.3f}", va="center", fontsize=8.8, fontweight="bold")
    ax.set_yticks(y_i)
    ax.set_yticklabels([lbl for _, lbl in iso_items], fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.44)
    ax.set_xlabel("最佳一對一雙射下之雙連詞轉移矩陣相關係數 Pearson r")
    ax.set_title("(D) 草藥篇 A<->B 二次指派同構映射：顯著同構但非單純一對一換字", fontsize=10.2, fontweight="bold")
    ax.grid(alpha=0.3, axis="x")

    fig.suptitle("第三階段深度破譯攻擊：同音等價類摺疊、前後綴乘積表分解、322 星號鑑識與 A<->B 圖同構映射", fontsize=13, fontweight="bold", y=0.98)
    out_p = FIG_DIR / "fig08_phase3_deep_attacks.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_p, ART_DIR / out_p.name)
    print("Saved and copied fig08_phase3_deep_attacks.png")


if __name__ == "__main__":
    main()
