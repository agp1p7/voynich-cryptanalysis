"""
18_plot_phase4_figures.py
Generates clean, non-overlapping publication figures for Phase IV:
- fig09_source_and_multimodal.png (Historical Latin Source Fingerprinting + 54-Folio Botanical CV FDR Test)
- fig10_lexicon_ergo6_isologs.png (300-Lexeme Canonical Dictionary, 180-Folio Leak Scan, & VMS-Ergo6 Benchmark)
Copies both figures into the artifact directory.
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


def make_fig09():
    d14 = json.loads((OUT_DIR / "14_source_text_fingerprinting.json").read_text(encoding="utf-8"))
    d15 = json.loads((OUT_DIR / "15_herbal_multimodal_vision.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.4), dpi=160)
    fig.subplots_adjust(wspace=0.40, hspace=0.32)

    # Panel A: Historical Latin Source Mean Paragraph Length — Raw (1x) vs Naibbe-Encrypted (3.74x) vs VMS Targets
    ax = axes[0, 0]
    cands = d14["historical_candidates"]
    short_names = [
        "Macer Floridus\n(11世紀草藥誌)",
        "Apicius\n(拉丁短醫食方)",
        "Petrarch\n(14世紀北義醫論)",
        "Pliny\n(自然史百科)",
        "Virgil Aeneidos\n(史詩對照組)",
    ]
    plain_lens = [c["plain_mean_para_words"] for c in cands]
    enc_lens = [c["naibbe_encrypted_mean_para_words"] for c in cands]
    x = np.arange(len(cands))
    wb = 0.35
    ax.bar(x - wb/2, plain_lens, width=wb, color="#2563eb", alpha=0.88, label="原文明文段落平均詞數 (1x 尺度)")
    ax.bar(x + wb/2, enc_lens, width=wb, color="#93c5fd", edgecolor="#1d4ed8", label="原版 Naibbe 加密後詞數 (3.74x 膨脹)")
    ax.axhline(d14["voynich_targets"]["starred_recipes_mean_words"], color="#dc2626", linestyle="--", linewidth=1.8, label="伏尼契星標配方平均長度 (39.9 詞)")
    ax.axhline(d14["voynich_targets"]["herbal_folios_mean_words"], color="#d97706", linestyle="-.", linewidth=1.8, label="伏尼契草藥單葉平均長度 (90.3 詞)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("每段落 / 條目平均詞數")
    ax.set_title("(A) 五部歷史拉丁典籍段落尺度檢定：揭露單雙字母密碼 3.74 倍膨脹限制", fontsize=10.3, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(alpha=0.3, axis="y")

    # Panel B: Super-Token Transition Spectrum L2 Distance vs Voynich
    ax = axes[0, 1]
    spec_dists = [c["super_spectrum_L2_dist_vs_VMS_recipes"] for c in cands]
    y_b = np.arange(len(cands))
    cols_b = ["#059669" if v < 0.30 else "#64748b" for v in spec_dists]
    bars_b = ax.barh(y_b, spec_dists, color=cols_b, height=0.52, alpha=0.88)
    for bar, v in zip(bars_b, spec_dists):
        ax.text(v + 0.012, bar.get_y() + bar.get_height()/2, f"{v:.3f}", va="center", fontsize=8.8, fontweight="bold")
    ax.set_yticks(y_b)
    ax.set_yticklabels([s.replace("\n", " ") for s in short_names], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.72)
    ax.set_xlabel("超詞轉移矩陣奇異值頻譜距離 L2 Distance (越小越貼近伏尼契)")
    ax.set_title("(B) 底本超詞句型頻譜比對：《Macer Floridus》草藥誌明顯優於散文醫論", fontsize=10.3, fontweight="bold")
    ax.grid(alpha=0.3, axis="x")

    # Panel C: 54-Folio Botanical Computer Vision Multimodal Test — Uncorrected vs FDR Corrected Hits
    ax = axes[1, 0]
    m_cats = [
        "未校正表面顯著數\n(raw p < 0.05)",
        "純隨機獨立檢定期望假陽性\n(400 x 0.05 = 20.0)",
        "Benjamini-Hochberg 校正後\n真實顯著數 (FDR q < 0.05)",
    ]
    m_vals = [
        d15["naive_uncorrected_p005_hits"],
        d15["expected_false_positives_at_005"],
        d15["fdr_q005_significant_hits"],
    ]
    xm = np.arange(3)
    bars_m = ax.bar(xm, m_vals, width=0.46, color=["#f59e0b", "#94a3b8", "#dc2626"], alpha=0.9)
    for bar, v in zip(bars_m, m_vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.8, f"{v}", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(m_cats, fontsize=8.6)
    ax.set_ylim(0, 32)
    ax.set_ylabel("命中假說組數 (共檢定 400 組)")
    ax.set_title("(C) 54 葉草藥圖視覺 x 超詞關聯：多重檢定校正後顯著數歸零 (FWER p=0.23)", fontsize=10.2, fontweight="bold")
    ax.grid(alpha=0.3, axis="y")

    # Panel D: Top 6 Candidate Visual-Lexical Correlations (Raw |rho| vs FDR q-value)
    ax = axes[1, 1]
    top6 = d15["top12_candidates"][:6]
    v_map = {
        "blue_flower_pct": "藍花色素",
        "heavy_root_mass_pct": "塊根面積",
        "red_flower_stem_pct": "紅花/紅莖",
        "green_foliage_pct": "綠葉覆蓋",
    }
    lbls_d = [
        f"{v_map.get(t['visual_feature'], t['visual_feature'])} x [{'/'.join(t['cluster_top_words'][:2])}]\n(raw p={t['raw_p']:.4f}, FDR q={t['fdr_q_value']:.2f})"
        for t in top6
    ]
    rhos = [abs(t["spearman_rho"]) for t in top6]
    yd = np.arange(len(top6))
    bars_d = ax.barh(yd, rhos, color="#64748b", height=0.52, alpha=0.85)
    ax.axvline(d15["permutation_null_max_rho_mean"], color="#dc2626", linestyle="--", linewidth=1.8,
               label=f"500次隨機洗牌最大 |rho| 均值 ({d15['permutation_null_max_rho_mean']:.2f})")
    for bar, v in zip(bars_d, rhos):
        ax.text(v + 0.01, bar.get_y() + bar.get_height()/2, f"{v:.3f}", va="center", fontsize=8.6)
    ax.set_yticks(yd)
    ax.set_yticklabels(lbls_d, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.58)
    ax.set_xlabel("斯皮爾曼等級相關絕對值 |Spearman rho|")
    ax.set_title("(D) 最高相關候選對剖析：全數落於隨機排列極值雜訊帶內 (q >= 0.23)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(alpha=0.3, axis="x")

    fig.suptitle("第四階段極限實測 (一)：中世紀拉丁醫典底本指紋比對與 54 葉草藥圖跨模態嚴格校正檢定", fontsize=13, fontweight="bold", y=0.98)
    out_p = FIG_DIR / "fig09_source_and_multimodal.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_p, ART_DIR / out_p.name)


def make_fig10():
    d16 = json.loads((OUT_DIR / "16_canonical_lexicon_and_isologs.json").read_text(encoding="utf-8"))
    d17 = json.loads((OUT_DIR / "17_ergo6_unified_prototype.json").read_text(encoding="utf-8"))
    d06 = json.loads((OUT_DIR / "06_markov_naibbe_autokey.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.4), dpi=160)
    fig.subplots_adjust(wspace=0.38, hspace=0.32)

    # Panel A: 300-Lexeme Canonical Dictionary Structural Role Distribution
    ax = axes[0, 0]
    roles = d16["canonical_lexicon_summary"]["role_distribution"]
    sorted_roles = sorted(roles.items(), key=lambda kv: kv[1], reverse=True)
    r_names = [k.split(" (")[1].rstrip(")") + f"\n[{k.split(' (')[0]}]" for k, _ in sorted_roles]
    r_cnts = [v for _, v in sorted_roles]
    yr = np.arange(len(sorted_roles))
    bars_r = ax.barh(yr, r_cnts, color="#2563eb", height=0.56, alpha=0.88)
    for bar, v in zip(bars_r, r_cnts):
        ax.text(v + 2.0, bar.get_y() + bar.get_height()/2, f"{v} 簇", va="center", fontsize=8.6, fontweight="bold")
    ax.set_yticks(yr)
    ax.set_yticklabels(r_names, fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(0, max(r_cnts) * 1.18)
    ax.set_xlabel("標準化核心詞元簇數量 (總計 300 簇，壓縮自 8,030 種表面詞型)")
    ax.set_title("(A) 全書 300 核心詞元辭典 (VL-001..300) 七大句法與版面功能結構", fontsize=10.3, fontweight="bold")
    ax.grid(alpha=0.3, axis="x")

    # Panel B: Whole-Manuscript 180-Folio Conditional Entropy Leak Scan (Zero >2.9 bit leaks!)
    ax = axes[0, 1]
    fh2 = d16["whole_manuscript_isolog_and_anomaly_scan"]["folio_h2_distribution"]
    # Plot lowest 5, mean, highest 5 folios vs Natural European Language zone (3.12 - 3.44 bits)
    lows = fh2["lowest_6_h2_folios"][:4]
    highs = list(reversed(fh2["highest_6_h2_folios"][:4]))
    seq_folios = lows + highs
    f_lbls = [f"{x['folio']} ({x['section']})" for x in seq_folios]
    f_vals = [x["h2_stream"] for x in seq_folios]
    xf = np.arange(len(seq_folios))
    ax.bar(xf, f_vals, width=0.52, color=["#60a5fa"]*4 + ["#dc2626"]*4, alpha=0.9)
    ax.axhspan(3.10, 3.45, color="#fef08a", alpha=0.55, label="自然印歐/閃米語系明文區間 (3.12-3.44 bits)")
    ax.axhline(fh2["mean_h2"], color="#1e293b", linestyle="--", linewidth=1.4, label=f"全書 180 葉平均 h2 = {fh2['mean_h2']:.2f} bits")
    ax.set_xticks(xf)
    ax.set_xticklabels(f_lbls, fontsize=8.4, rotation=15)
    ax.set_ylim(0, 3.65)
    ax.set_ylabel("單葉條件字元熵 h2 (bits/char)")
    ax.set_title("(B) 全書 180 葉地毯式滲漏掃描：最高葉 f67r2 僅 2.23b，零未加密明文滲漏", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(alpha=0.3, axis="y")

    # Panel C: VMS-Ergo6 Tachygraphic Single-Sheet Prototype vs Vanilla Naibbe vs Real Voynich
    ax = axes[1, 0]
    vt = d17["voynich_target"]
    eg = d17["ergo6_prototype"]
    vn = next(m for m in d06["model_comparison"] if "Vanilla Naibbe" in m["name"])

    comp_labels = [
        "15k 詞庫量\n(千詞)",
        "單字元熵\nH1 (bits)",
        "條件字元熵\nh2 (bits)",
        "配方平均長\n(十詞單位)",
        "正文 qo- 率\n(十百分比)",
        "主題聚集度\nTopicMI x10",
    ]
    v_vec = [vt["vocab_size"]/1000, vt["H1_no_space"], vt["h2_stream"], vt["encrypted_apicius_mean_recipe_tokens"]/10, vt["prose_qo_pct"]/10, vt["topical_keyword_excess_MI_bits"]*10]
    e_vec = [eg["vocab_size"]/1000, eg["H1_no_space"], eg["h2_stream"], eg["encrypted_apicius_mean_recipe_tokens"]/10, eg["prose_qo_pct"]/10, eg["topical_keyword_excess_MI_bits"]*10]
    n_vec = [vn["vocab_size"]/1000, vn["H1_no_space"], vn["h2_stream"], 102.8/10, 1.85, vn["topical_keyword_excess_MI_bits"]*10]

    xc = np.arange(len(comp_labels))
    bw = 0.26
    ax.bar(xc - bw, v_vec, width=bw, color="#dc2626", label="伏尼契原稿實測目標")
    ax.bar(xc, e_vec, width=bw, color="#059669", label="VMS-Ergo6 單頁速記原型機 (本專案重建)")
    ax.bar(xc + bw, n_vec, width=bw, color="#2563eb", label="原版 Naibbe 2025 (配方暴增至10.3、主題歸零)")
    ax.set_xticks(xc)
    ax.set_xticklabels(comp_labels, fontsize=8.3)
    ax.set_ylabel("正規化指標數值")
    ax.set_title("(C) 單頁零道具 VMS-Ergo6 原型機：同時修正配方長度膨脹與主題歸零缺陷", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0)
    ax.grid(alpha=0.3, axis="y")

    # Panel D: Discovered Cross-Folio Homophonic Isologs (Lexeme Jaccard vs Surface Word Jaccard)
    ax = axes[1, 1]
    isologs = d16["whole_manuscript_isolog_and_anomaly_scan"]["top10_homophonic_isologs"][:7]
    i_lbls = [f"{it['folio_1'].split(',')[0]} ({it['sec_1']}) <-> {it['folio_2'].split(',')[0]} ({it['sec_2']})" for it in isologs]
    lex_j = [it["lexeme_jaccard"] * 100 for it in isologs]
    surf_j = [it["surface_word_jaccard"] * 100 for it in isologs]
    yi = np.arange(len(isologs))
    bh = 0.36
    ax.barh(yi - bh/2, lex_j, height=bh, color="#7c3aed", alpha=0.9, label="去同音核心詞元重疊率 (Lexeme Jaccard %)")
    ax.barh(yi + bh/2, surf_j, height=bh, color="#cbd5e1", edgecolor="#475569", label="表面原詞重疊率 (Surface Jaccard %)")
    ax.set_yticks(yi)
    ax.set_yticklabels(i_lbls, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_xlabel("跨葉平行行詞彙重疊率 (%)")
    ax.set_title("(D) 全書百萬行對掃描發現 157 組「跨葉同源重加密句對 (Homophonic Isologs)」", fontsize=10.1, fontweight="bold")
    ax.legend(fontsize=8.1, loc="lower right")
    ax.grid(alpha=0.3, axis="x")

    fig.suptitle("第四階段極限實測 (二)：300 核心詞元辭典、全書零明文滲漏證明、VMS-Ergo6 原型機與跨葉同源句對", fontsize=13, fontweight="bold", y=0.98)
    out_p = FIG_DIR / "fig10_lexicon_ergo6_isologs.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_p, ART_DIR / out_p.name)


if __name__ == "__main__":
    make_fig09()
    make_fig10()
    print("Generated and copied fig09_source_and_multimodal.png and fig10_lexicon_ergo6_isologs.png")
