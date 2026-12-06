"""
24_plot_phase5_and_update.py
Generates Phase V publication-grade figures (strictly ASCII ~ and <-> in Matplotlib text):
- fig11_isolog_algebra_and_labels.png:
    (A) 423 In-Situ Cross-Folio Isolog Substitution Mechanism Breakdown
    (B) Top 12 Empirically Attested In-Situ Homophone Equations (Needleman-Wunsch Aligned)
    (C) Same-Page Diagram Label (@L) vs Prose (@P) Grounding Test across 3 Sections (Levels 1-4)
    (D) Nine-Rosettes Foldout (<fRos>) Internal Proclitic Switch (qo- vs o-) & 3x3 Grid Jaccard
- fig12_vernacular_cosmos_stego.png:
    (A) Pre-1501 Romance Vernacular vs Latin Elided Clitic & Split-Compound Fit
    (B) Astronomical Radial Diagram Numerology (29 Diagrams: 30-deg, 15-deg, 28 Manzil, 12/24h, Wind Rose)
    (C) Canonical-Lexeme QAP Identifiability Wall (1-to-1 Control vs Ergo6 Control vs 9 Languages)
    (D) Cardano/Trithemius Skip-Decimation (k=1..12) & Vertical Acrostic/Telestic Audit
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


def make_fig11():
    d19 = json.loads((OUT_DIR / "19_isolog_alignment_automaton.json").read_text(encoding="utf-8"))
    d20 = json.loads((OUT_DIR / "20_same_page_label_grounding.json").read_text(encoding="utf-8"))
    d22 = json.loads((OUT_DIR / "22_cosmological_rosettes_spatial.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(17.4, 11.6), dpi=160)
    fig.subplots_adjust(wspace=0.38, hspace=0.34)

    # Panel A: 423 In-Situ Substitution Mechanisms
    ax = axes[0, 0]
    mech_labels = [
        "跨子表完全異形同音\n(lchedy <-> qokeey)",
        "同詞幹前綴表切換\n(qok- <-> ok- <-> l-)",
        "連鉤與豎筆自由變體\n(e <-> ee, aiin <-> ain)",
        "連拱與絞架對偶替換\n(ch <-> sh, k <-> t)",
        "同前綴詞尾表切換\n(-edy <-> -eey <-> -ol)",
    ]
    mech_vals = [
        v["pct_of_substitutions"]
        for v in d19["mutation_mechanism_breakdown"].values()
    ]
    mech_cnts = [
        v["count"]
        for v in d19["mutation_mechanism_breakdown"].values()
    ]
    y_a = np.arange(len(mech_labels))
    cols_a = ["#1d4ed8", "#2563eb", "#0d9488", "#059669", "#64748b"]
    bars_a = ax.barh(y_a, mech_vals, color=cols_a, height=0.55, alpha=0.90)
    for bar, pct, cnt in zip(bars_a, mech_vals, mech_cnts):
        ax.text(pct + 0.8, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}% ({cnt} 次)", va="center", fontsize=8.8, fontweight="bold")
    ax.set_yticks(y_a)
    ax.set_yticklabels(mech_labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 56)
    ax.set_xlabel("占 423 組原位替換事件比例 (%)")
    ax.set_title("(A) 155 組跨葉同源句對對齊：五大同音變異機制拆解 (n=423)", fontsize=10.3, fontweight="bold")
    ax.grid(alpha=0.3, axis="x")

    # Panel B: Top 12 Attested In-Situ Word Equations
    ax = axes[0, 1]
    top12 = d19["top25_in_situ_word_equations"][:12]
    eq_names = [item[0].replace("===", "<->") for item in top12]
    eq_cnts = [item[1] for item in top12]
    y_b = np.arange(len(top12))
    bars_b = ax.barh(y_b, eq_cnts, color="#7c3aed", height=0.58, alpha=0.86)
    for bar, cnt in zip(bars_b, eq_cnts):
        ax.text(cnt + 0.4, bar.get_y() + bar.get_height() / 2, f"{cnt}", va="center", fontsize=8.6, fontweight="bold")
    ax.set_yticks(y_b)
    ax.set_yticklabels(eq_names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 28)
    ax.set_xlabel("跨葉平行句原位對齊重現次數")
    ax.set_title("(B) 高頻跨葉原位同音等價式 Top 12 (Needleman-Wunsch 實證)", fontsize=10.3, fontweight="bold")
    ax.grid(alpha=0.3, axis="x")

    # Panel C: Same-Page Label (@L) vs Running Prose (@P) Grounding Test
    ax = axes[1, 0]
    cats_c = [
        "藥學篇 (244 標籤)\n表面精確 / 詞元折疊",
        "沐浴篇 (82 標籤)\no->qo 屈折 / 詞元折疊",
        "宇宙篇 (489 標籤)\no->qo 屈折 / 詞元折疊",
    ]
    obs_l2 = [
        d20["pharmaceutical"]["level2_o_to_qo_inflected_match"]["same_page_hit_pct"],
        d20["balneological"]["level2_o_to_qo_inflected_match"]["same_page_hit_pct"],
        d20["cosmological"]["level2_o_to_qo_inflected_match"]["same_page_hit_pct"],
    ]
    null_l2 = [
        d20["pharmaceutical"]["level2_o_to_qo_inflected_match"]["other_page_null_mean_pct"],
        d20["balneological"]["level2_o_to_qo_inflected_match"]["other_page_null_mean_pct"],
        d20["cosmological"]["level2_o_to_qo_inflected_match"]["other_page_null_mean_pct"],
    ]
    obs_l4 = [
        d20["pharmaceutical"]["level4_canonical_lexeme_match"]["same_page_hit_pct"],
        d20["balneological"]["level4_canonical_lexeme_match"]["same_page_hit_pct"],
        d20["cosmological"]["level4_canonical_lexeme_match"]["same_page_hit_pct"],
    ]
    null_l4 = [
        d20["pharmaceutical"]["level4_canonical_lexeme_match"]["other_page_null_mean_pct"],
        d20["balneological"]["level4_canonical_lexeme_match"]["other_page_null_mean_pct"],
        d20["cosmological"]["level4_canonical_lexeme_match"]["other_page_null_mean_pct"],
    ]
    x_c = np.arange(3)
    w_c = 0.19
    ax.bar(x_c - 1.5 * w_c, obs_l2, width=w_c, color="#2563eb", label="同頁實測 (o<->qo 屈折)")
    ax.bar(x_c - 0.5 * w_c, null_l2, width=w_c, color="#93c5fd", label="跨頁虛無基準 (o<->qo)")
    ax.bar(x_c + 0.5 * w_c, obs_l4, width=w_c, color="#d97706", label="同頁實測 (VL-300 詞元)")
    ax.bar(x_c + 1.5 * w_c, null_l4, width=w_c, color="#fde68a", edgecolor="#b45309", label="跨頁虛無基準 (VL-300)")
    p_notes = ["p=0.72 / p=0.59", "p=0.091 / p=0.16", "p=0.17 / p=0.13"]
    for idx_i, pn in enumerate(p_notes):
        top_y = max(obs_l4[idx_i], null_l4[idx_i])
        ax.text(idx_i, top_y + 2.0, f"檢定 {pn}\n(無顯著同頁耦合)", ha="center", fontsize=8.0, color="#334155", fontweight="bold")
    ax.set_xticks(x_c)
    ax.set_xticklabels(cats_c, fontsize=8.6)
    ax.set_ylim(0, 78)
    ax.set_ylabel("圖表標籤於正文重現率 (%)")
    ax.set_title("(C) 同頁插圖標籤與段落正文重現率檢定：證實圖文分流獨立抄錄", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.8, ncol=2, loc="upper left")
    ax.grid(alpha=0.3, axis="y")

    # Panel D: Nine-Rosettes (<fRos>) Internal Proclitic Switch & 3x3 Grid
    ax = axes[1, 1]
    ros_st = d22["rosettes_foldout_analysis"]["rosette_and_adjacent_foldout_folios"]
    r_cats = [
        "fRos 圖內獨立標籤\n(@L0, n=168)",
        "fRos 鑲嵌短段落\n(@Pb, 同張摺頁)",
        "f86v4 摺頁背圖文頁\n(n=191)",
        "f86v3 摺頁背散文頁\n(n=281)",
        "f86v6 摺頁背純文本\n(n=490)",
    ]
    r_qo = [
        ros_st["fRos"]["qo_pct_labels"],
        ros_st["fRos"]["qo_pct_paragraphs"],
        ros_st["f86v4"]["qo_pct"],
        ros_st["f86v3"]["qo_pct"],
        ros_st["f86v6"]["qo_pct"],
    ]
    xr = np.arange(len(r_cats))
    cols_r = ["#dc2626", "#059669", "#0284c7", "#2563eb", "#1d4ed8"]
    bars_r = ax.bar(xr, r_qo, width=0.50, color=cols_r, alpha=0.90)
    for bar, v in zip(bars_r, r_qo):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.2f}%", ha="center", fontsize=8.8, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_cats, fontsize=8.2)
    ax.set_ylim(0, 21.5)
    ax.set_ylabel("前附著詞前綴 qo- 出現率 (%)")
    ax.set_title("(D) 九連玫瑰宇宙大摺頁 (Quire N)：單張羊皮紙內證實 qo- 語法切換律", fontsize=10.1, fontweight="bold")
    ax.annotate(
        f"fRos 標籤 o- 高達 {ros_st['fRos']['o_pct_labels']:.1f}%\n四角城池玫瑰詞元重疊 Jaccard=0.115\n(高於四正邊環 0.070 達 +64%)",
        xy=(0, 0.8), xytext=(0.55, 14.8),
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.4),
        fontsize=8.3, bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#fca5a5")
    )
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle("伏尼契手稿第五階段實證（一）：423 組跨葉原位同音代數、同頁圖文獨立性與九連玫瑰摺頁檢定", fontsize=13.0, fontweight="bold", y=0.98)
    out_p = FIG_DIR / "fig11_isolog_algebra_and_labels.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_p, ART_DIR / out_p.name)
    print(f"Saved and copied {out_p.name}")


def make_fig12():
    d21 = json.loads((OUT_DIR / "21_northern_italian_vernacular.json").read_text(encoding="utf-8"))
    d22 = json.loads((OUT_DIR / "22_cosmological_rosettes_spatial.json").read_text(encoding="utf-8"))
    d23 = json.loads((OUT_DIR / "23_lexeme_qap_blind_decipherment.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(17.6, 11.8), dpi=160)
    fig.subplots_adjust(wspace=0.40, hspace=0.35)

    # Panel A: Pre-1501 Romance Vernacular vs Latin Elision & Split-Compound %
    ax = axes[0, 0]
    lang_order = [
        ("Catalan (加泰隆尼亞語)", "加泰隆尼亞語"),
        ("Occitan-Provencal (南法奧克語)", "奧克普羅旺斯語"),
        ("Old/Middle French (古法語玫瑰傳奇)", "古法語"),
        ("Friulian (北義弗留利語)", "北義弗留利語"),
        ("Tuscan Italian (但丁托斯卡納俗語)", "托斯卡納俗語"),
        ("Venetian (北義威尼斯方言)", "北義威尼斯方言"),
        ("Vulgar Recipe Latin (Apicius 食譜拉丁文)", "Apicius 食譜拉丁文"),
        ("Medieval Herbal Latin (Macer 草藥拉丁文)", "Macer 草藥拉丁文"),
        ("Classical Latin (Virgil 古典拉丁文)", "古典拉丁文"),
    ]
    vern_db = d21["vernacular_and_latin_comparison"]
    y_a = np.arange(len(lang_order))
    elided_vals = [vern_db[k]["natural_apostrophe_elision_pct"] for k, _ in lang_order]
    split_vals = [vern_db[k]["pre1501_scribal_metrics"]["split_compound_pct"] for k, _ in lang_order]
    h_bar = 0.36
    ax.barh(y_a - h_bar / 2, elided_vals, height=h_bar, color="#0284c7", alpha=0.88, label="自然省音前附著詞率 (l'/d'/s'/qu' %)")
    ax.barh(y_a + h_bar / 2, split_vals, height=h_bar, color="#ea580c", alpha=0.88, label="1501 撇號發明前手抄複合切分率 (%)")
    vms_split = d21["voynich_currier_b_target"]["split_compound_pct"]
    ax.axvline(vms_split, color="#dc2626", linestyle="--", linewidth=1.8, label=f"伏尼契 Currier B 實測切分率 ({vms_split:.2f}%)")
    ax.set_yticks(y_a)
    ax.set_yticklabels([lbl for _, lbl in lang_order], fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 8.2)
    ax.set_xlabel("占總詞元比例 (%)")
    ax.set_title("(A) 1501 年撇號問世前書寫模擬：北義與奧克加泰隆俗語自然重現高附著切分", fontsize=10.1, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(alpha=0.3, axis="x")

    # Panel B: Astronomical Radial Numerology (29 Diagrams)
    ax = axes[0, 1]
    sys_counts = d22["astronomical_system_counts"]
    sys_items = [
        ("黃道單宮 30 度制\n(30 deg)", sys_counts.get("黃道單宮 30 度制 (30 Degrees of Sign)", 0), "#2563eb"),
        ("半宮 15 度對開制\n(15+15 deg)", sys_counts.get("半宮 15 度對開制 (Half-Sign 15+15=30 Degrees)", 0), "#3b82f6"),
        ("二十八宿月站制\n(28 Manzil)", sys_counts.get("二十八宿月站制 (28 Lunar Mansions / Manzil)", 0), "#7c3aed"),
        ("十二宮 / 二十四時\n(12 / 24h)", sys_counts.get("十二宮/二十四時辰制 (12 Signs / 24 Hours)", 0), "#059669"),
        ("羅盤風向玫瑰制\n(Wind Rose)", sys_counts.get("中世紀羅盤風向玫瑰制 (8/16-Point Wind Rose)", 0), "#0d9488"),
        ("非標準混合分區\n(9/13/14 格)", sys_counts.get("非標準/混合分區", 0), "#94a3b8"),
    ]
    xb = np.arange(len(sys_items))
    b_vals = [x[1] for x in sys_items]
    b_cols = [x[2] for x in sys_items]
    bars_b = ax.bar(xb, b_vals, width=0.52, color=b_cols, alpha=0.90)
    for bar, v in zip(bars_b, b_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v} 幅", ha="center", fontsize=8.8, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([x[0] for x in sys_items], fontsize=8.0)
    ax.set_ylim(0, 9.8)
    ax.set_ylabel("天文與宇宙篇圓環圖數量 (共 29 幅)")
    ax.set_title("(B) 29 幅星圖輻射分區普查：西方黃道 30 度與阿拉伯拉丁二十八宿並存", fontsize=10.1, fontweight="bold")
    ax.grid(alpha=0.3, axis="y")

    # Panel C: Blind Canonical-Lexeme QAP Identifiability Wall
    ax = axes[1, 0]
    qap_rows = [
        ("1對1 單純詞替換正對照 (Apicius)", d23["positive_control_1to1_apicius"]["z_score"], "#16a34a"),
        ("Ergo6 同音加密正對照 (Apicius)", d23["positive_control_ergo6_apicius_vs_apicius"]["z_score"], "#f59e0b"),
        ("Ergo6 跨語言語法負對照 (對德語)", d23["negative_control_ergo6_apicius_vs_german"]["z_score"], "#dc2626"),
        ("伏尼契 B <-> 托斯卡納俗語", d23["voynich_currier_b_lexeme_qap"]["Tuscan Italian (但丁義大利俗語)"]["z_score"], "#2563eb"),
        ("伏尼契 B <-> 南法奧克語", d23["voynich_currier_b_lexeme_qap"]["Occitan-Provencal (南法奧克語)"]["z_score"], "#2563eb"),
        ("伏尼契 B <-> 喬叟中古英語", d23["voynich_currier_b_lexeme_qap"]["Middle English (喬叟中古英語)"]["z_score"], "#2563eb"),
        ("伏尼契 B <-> 北義威尼斯方言", d23["voynich_currier_b_lexeme_qap"]["Venetian (北義威尼斯方言)"]["z_score"], "#2563eb"),
        ("伏尼契 B <-> 尼伯龍根中古德語", d23["voynich_currier_b_lexeme_qap"]["Early German (尼伯龍根中古德語)"]["z_score"], "#2563eb"),
        ("伏尼契 B <-> 古典拉丁文", d23["voynich_currier_b_lexeme_qap"]["Classical Latin (Virgil 古典拉丁文)"]["z_score"], "#2563eb"),
    ]
    yc = np.arange(len(qap_rows))
    z_vals = [r[1] for r in qap_rows]
    c_cols = [r[2] for r in qap_rows]
    bars_c = ax.barh(yc, z_vals, color=c_cols, height=0.56, alpha=0.88)
    for bar, zv in zip(bars_c, z_vals):
        ax.text(zv + 0.3, bar.get_y() + bar.get_height() / 2, f"z = +{zv:.2f}", va="center", fontsize=8.3, fontweight="bold")
    ax.axvspan(4.0, 7.8, color="#fef3c7", alpha=0.45, label="跨語言普遍齊夫語法共性帶 (z ~ +4..+7.3)")
    ax.set_yticks(yc)
    ax.set_yticklabels([r[0] for r in qap_rows], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 22.0)
    ax.set_xlabel("保留測試集 (Held-Out 50%) 雙連圖同構排列檢定 z 分數")
    ax.set_title("(C) 詞元級盲解可識別性極限：6 列同音拆合抹除 77.5% 特異性 (解釋假破譯成因)", fontsize=9.9, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(alpha=0.3, axis="x")

    # Panel D: Cardano Skip-Decimation (k=1..12) & Acrostic Audit
    ax = axes[1, 1]
    dec = d23["cardano_trithemius_skip_decimation"]
    ks = [r["step_k"] for r in dec]
    h2_w = [r["word_stream_h2_bits"] for r in dec]
    h2_i = [r["initial_letter_h2_bits"] for r in dec]
    ax.plot(ks, h2_w, "o-", color="#2563eb", linewidth=2.2, markersize=6, label="每第 k 詞抽取流條件字元熵 h2 (含空白)")
    ax.plot(ks, h2_i, "s--", color="#7c3aed", linewidth=2.0, markersize=5.5, label="每第 k 詞首字母抽取流 h2 (無空白)")
    ax.axhline(3.25, color="#dc2626", linestyle=":", linewidth=1.8, label="歐洲自然語言明文基準帶 (~3.2-3.5 bits)")
    acr = d23["renaissance_acrostic_telestic_audit"]
    p_init = acr["paragraph_initials (<%>)"]
    ax.annotate(
        f"724 段藏頭首字檢定: IoC={p_init['ioc']:.3f}\n前三絞架字 p/t/k 壟斷達 79.1%\n拉丁雙連圖增益 LL={p_init['ll_gain_over_shuffled']:+.3f} (無藏頭詩)",
        xy=(6, 1.70), xytext=(3.3, 2.12),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.3),
        fontsize=8.2, bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#94a3b8")
    )
    ax.set_xticks(ks)
    ax.set_ylim(1.4, 3.6)
    ax.set_xlabel("卡爾達諾 / 特里塞米烏斯跳字格柵步長 k")
    ax.set_ylabel("條件字元熵 h2 (bits/char)")
    ax.set_title("(D) 跳字格柵隱寫 (k=1..12) 與段落藏頭詩檢定：全面排除遮罩廢詞隱寫假說", fontsize=9.9, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(alpha=0.3)

    fig.suptitle("伏尼契手稿第五階段實證（二）：北義奧克俗語附著詞、二十八宿星圖、盲解極限與隱寫檢定", fontsize=13.0, fontweight="bold", y=0.98)
    out_p = FIG_DIR / "fig12_vernacular_cosmos_stego.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_p, ART_DIR / out_p.name)
    print(f"Saved and copied {out_p.name}")


if __name__ == "__main__":
    make_fig11()
    make_fig12()
