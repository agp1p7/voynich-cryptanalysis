"""
01_vision_paleography.py
Computer vision & digital paleography analysis on Internet Archive scans of
Yale Beinecke MS 408 (The Voynich Manuscript):
1. Forensics of IA `scandata.xml` (209 leaves, foldout detection) & ABBYY OCR failure analysis.
2. Multi-channel ink & pigment separation on f1r (leaf n2, 1-based page 3) and f2r (leaf n4):
   - Iron-gall text ink vs. red rubrication/initials vs. green copper pigment & bleed-through.
3. Local background normalization, horizontal line-profile detection, and physical intra-line
   pixel gap distribution on f1r (testing bimodal intra-word vs. inter-word spacing).
4. High-contrast enhancement of f1r Line 1 ("fachys.ykal.ar.ataiin...") + right-margin Roman
   alphabet sequence, and end-leaves (n205-n207) to locate f116v ("anchiton oladabas").
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageOps, ImageEnhance
from scipy.ndimage import uniform_filter, label, find_objects
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
IMG_DIR = BASE_DIR / "data" / "images"
CORPUS_DIR = BASE_DIR / "data" / "corpus"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def analyze_scandata_and_ocr():
    scandata_path = CORPUS_DIR / "ia_scandata.xml"
    ocr_path = CORPUS_DIR / "ia_abbyy_ocr_djvu.txt"

    tree = ET.parse(scandata_path)
    root = tree.getroot()
    pages = root.findall(".//page")
    widths, heights = [], []
    foldouts = []
    for p in pages:
        leaf_num = int(p.attrib.get("leafNum", -1))
        w_el = p.find("origWidth")
        h_el = p.find("origHeight")
        if w_el is not None and h_el is not None:
            w, h = int(w_el.text), int(h_el.text)
            widths.append(w)
            heights.append(h)
            if w > 3500:  # Foldout leaves are much wider than standard ~2400px leaves
                foldouts.append({"leafNum": leaf_num, "origWidth": w, "origHeight": h})

    ocr_text = ocr_path.read_text(encoding="utf-8", errors="replace")
    ocr_lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
    ocr_words = re.findall(r"[A-Za-z0-9]+", ocr_text)

    # Identify bookplate English words vs gibberish OCR noise
    known_bookplate = {"beinecke", "library", "yale", "university", "gift", "hans", "kraus", "ms", "408"}
    bookplate_hits = [w for w in ocr_words if w.lower() in known_bookplate]
    non_bookplate_tokens = [w for w in ocr_words if w.lower() not in known_bookplate]

    return {
        "total_ia_leaves": len(pages),
        "median_orig_width_px": int(np.median(widths)) if widths else 0,
        "median_orig_height_px": int(np.median(heights)) if heights else 0,
        "foldout_leaf_count": len(foldouts),
        "sample_foldouts": foldouts[:8],
        "abbyy_ocr_total_bytes": len(ocr_text.encode("utf-8")),
        "abbyy_ocr_nonempty_lines": len(ocr_lines),
        "abbyy_ocr_alnum_tokens": len(ocr_words),
        "bookplate_recognized_tokens": bookplate_hits,
        "voynich_body_false_ocr_tokens_count": len(non_bookplate_tokens),
        "voynich_body_false_ocr_top15": Counter(non_bookplate_tokens).most_common(15),
        "sample_ocr_gibberish_lines": ocr_lines[5:18],
    }


def analyze_f1r_vision():
    img_path = IMG_DIR / "n002_f1r_page3.jpg"
    im = Image.open(img_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    H, W, _ = arr.shape

    # Crop central parchment region (excluding black scan border)
    y0, y1 = int(0.07 * H), int(0.92 * H)
    x0, x1 = int(0.08 * W), int(0.88 * W)
    crop = arr[y0:y1, x0:x1]
    cH, cW, _ = crop.shape

    # Local illumination / vellum background estimation via large box filter
    gray = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
    bg = uniform_filter(gray, size=65)
    norm_ink = np.clip(bg - gray, 0, 1)  # Higher = darker ink relative to local vellum

    # Adaptive ink binary mask (iron-gall ink strokes)
    thresh = np.percentile(norm_ink, 86.5)
    ink_mask = norm_ink > thresh

    # Chromatic separation on f1r:
    # Reddish ornamental initials / rubrication: high (R - G) relative to vellum median
    rg_diff = crop[:, :, 0] - crop[:, :, 1]
    rg_bg = uniform_filter(rg_diff, size=85)
    red_signal = rg_diff - rg_bg
    red_mask = (red_signal > 0.045) & (gray < 0.72)

    # Greenish bleed-through from f1v leaves: high (G - R) and darker than parchment
    gr_diff = crop[:, :, 1] - crop[:, :, 0]
    green_bleed_mask = (gr_diff > -0.04) & (gray < np.percentile(gray, 45)) & (~ink_mask)

    # Horizontal projection profile across main text area (left 75% of parchment crop to avoid right margin stains)
    text_zone = ink_mask[:, :int(0.82 * cW)]
    horiz_proj = text_zone.mean(axis=1)
    smooth_proj = uniform_filter(horiz_proj, size=9)

    peaks, props = find_peaks(smooth_proj, height=0.06, distance=24, prominence=0.025)

    # Measure intra-line horizontal ink-free gaps (in pixels) along detected text lines!
    intra_line_gaps = []
    glyph_widths = []
    for py in peaks:
        band = text_zone[max(0, py - 10):min(cH, py + 11), :]
        col_has_ink = band.sum(axis=0) >= 2  # Column contains stroke pixels
        # Find first and last ink column in this line
        ink_cols = np.where(col_has_ink)[0]
        if len(ink_cols) < 30:
            continue
        line_slice = col_has_ink[ink_cols[0]:ink_cols[-1] + 1]
        # Run-length encoding of True (ink) and False (gap)
        changes = np.diff(line_slice.astype(int))
        starts = np.concatenate(([0], np.where(changes != 0)[0] + 1))
        lengths = np.diff(np.concatenate((starts, [len(line_slice)])))
        states = line_slice[starts]
        for st, ln in zip(states, lengths):
            if st:
                if 2 <= ln <= 90:
                    glyph_widths.append(int(ln))
            else:
                if 1 <= ln <= 70:
                    intra_line_gaps.append(int(ln))

    gaps_arr = np.array(intra_line_gaps)
    # Classify narrow kerning/uncertain gaps (1-5 px) vs definite word spaces (6-45 px)
    narrow_gaps = int(np.sum((gaps_arr >= 1) & (gaps_arr <= 5)))
    medium_uncertain_gaps = int(np.sum((gaps_arr >= 6) & (gaps_arr <= 11)))
    wide_word_gaps = int(np.sum((gaps_arr >= 12) & (gaps_arr <= 45)))

    # Generate Figure 1: f1r Computer Vision & Paleographic Segmentation
    fig = plt.figure(figsize=(15, 10.5), dpi=160)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.15, 1.0], height_ratios=[1.25, 1.0], hspace=0.28, wspace=0.24)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(crop)
    for py in peaks:
        ax1.axhline(py, color="#00e5ff", alpha=0.45, linewidth=0.8)
    ax1.set_title(f"(A) 第3頁 (f1r) 原圖與列基準線 (偵測 {len(peaks)} 列)", fontsize=10, fontweight="bold")
    ax1.axis("off")

    # Overlay visualization: iron-gall ink in dark navy, red initials in crimson
    vis_sep = np.ones_like(crop) * 0.97
    vis_sep[ink_mask] = [0.12, 0.18, 0.30]
    vis_sep[red_mask] = [0.85, 0.12, 0.15]
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(vis_sep)
    ax2.set_title("(B) 墨跡分離 (深藍=鐵膽墨水，紅=朱砂首字)", fontsize=10, fontweight="bold")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    y_coords = np.arange(cH)
    ax3.plot(horiz_proj, y_coords, color="#94a3b8", linewidth=0.8, label="原始列墨跡密度")
    ax3.plot(smooth_proj, y_coords, color="#1d4ed8", linewidth=1.6, label="平滑列密度曲線")
    ax3.scatter(smooth_proj[peaks], peaks, color="#dc2626", s=22, zorder=5, label="文字基準線峰值")
    ax3.invert_yaxis()
    ax3.set_xlabel("水平墨跡覆蓋率")
    ax3.set_ylabel("垂直像素座標 (px)")
    ax3.set_title("(C) f1r 四大段落與列距投影剖面", fontsize=10.5, fontweight="bold")
    ax3.legend(fontsize=8.5, loc="lower right")
    ax3.grid(alpha=0.25)

    # Zoom-in on Line 1 ("fachys.ykal.ar.ataiin.shol.shory.cthres.y.kor.sholdy") + right symbol
    ax4 = fig.add_subplot(gs[1, 0:2])
    l1_y0 = max(0, peaks[0] - 32) if len(peaks) > 0 else 40
    l1_y1 = min(cH, peaks[1] + 28) if len(peaks) > 1 else 140
    line1_crop = crop[l1_y0:l1_y1, :int(0.92 * cW)]
    # Enhance contrast gently for legibility
    p2, p98 = np.percentile(line1_crop, (2, 98))
    line1_enh = np.clip((line1_crop - p2) / max(1e-5, (p98 - p2)), 0, 1)
    ax4.imshow(line1_enh)
    ax4.set_title(
        "(D) f1r 首兩列高對比放大檢視 — 首列 EVA 轉寫：fachys . ykal . ar . ataiin . shol . shory . cthres . y . kor . sholdy",
        fontsize=10.5, fontweight="bold"
    )
    ax4.axis("off")

    # Intra-line horizontal pixel gap distribution
    ax5 = fig.add_subplot(gs[1, 2])
    bins = np.arange(1, 46, 2)
    ax5.hist(gaps_arr[gaps_arr <= 45], bins=bins, color="#3b82f6", edgecolor="white", alpha=0.88)
    ax5.axvline(5.5, color="#f59e0b", linestyle="--", linewidth=1.5, label="字內連筆間隙上界 (~5px)")
    ax5.axvline(11.5, color="#dc2626", linestyle="--", linewidth=1.5, label="明確詞間空白下界 (~12px)")
    ax5.set_title("(E) f1r 列內水平空白間距分布 (雙峰/過渡帶)", fontsize=10.5, fontweight="bold")
    ax5.set_xlabel("水平無墨像素寬度 (px)")
    ax5.set_ylabel("出現次數")
    ax5.legend(fontsize=8)
    ax5.grid(alpha=0.25)

    fig.suptitle("伏尼契手稿首葉 (f1r / Archive.org 第3頁) 電腦視覺墨跡分離與物理詞間距實證分析", fontsize=13, fontweight="bold", y=0.98)
    fig_out = FIG_DIR / "fig01_f1r_vision_segmentation.png"
    fig.savefig(fig_out, bbox_inches="tight")
    plt.close(fig)

    return {
        "image_dimensions_wh": [W, H],
        "crop_dimensions_wh": [cW, cH],
        "detected_text_lines_on_f1r": int(len(peaks)),
        "ink_coverage_fraction": round(float(ink_mask.mean()), 4),
        "red_rubric_pixel_count": int(red_mask.sum()),
        "intra_line_gap_total_measured": int(len(gaps_arr)),
        "narrow_intraword_gaps_1_5px": narrow_gaps,
        "ambiguous_transition_gaps_6_11px": medium_uncertain_gaps,
        "definite_word_spaces_12_45px": wide_word_gaps,
        "ambiguous_to_word_space_ratio": round(medium_uncertain_gaps / max(1, wide_word_gaps + medium_uncertain_gaps), 4),
        "median_glyph_component_width_px": float(np.median(glyph_widths)) if glyph_widths else 0.0,
    }


def create_folio_comparison_gallery():
    """Creates a multi-folio visual & pigment inspection panel across Herbal, Zodiac, Balneological, and End-leaves."""
    panels = [
        ("n004_f2r_herbal.jpg", "草藥篇 f2r (矢車菊類植物與雙段文本)"),
        ("n126_f70v2_pisces.jpg", "黃道星象篇 f70v2 (雙魚座同心圓星圖與月份標籤)"),
        ("n142_balneological.jpg", "沐浴/生物篇 (管線水池女性人物與高密度文本)"),
        ("n206_end_leaf206.jpg", "手稿末段葉面 n206 (後人邊註/拉丁字母筆跡檢視)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5.4), dpi=160)
    pigment_stats = {}

    for ax, (fname, title) in zip(axes, panels):
        p = IMG_DIR / fname
        if not p.exists():
            ax.axis("off")
            continue
        im = Image.open(p).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        h, w, _ = arr.shape
        sub = arr[int(0.06*h):int(0.94*h), int(0.06*w):int(0.94*w)]
        # Quantify green copper pigment vs red/brown iron-oxide pigment
        g_excess = sub[:, :, 1] - 0.5 * (sub[:, :, 0] + sub[:, :, 2])
        r_excess = sub[:, :, 0] - 0.5 * (sub[:, :, 1] + sub[:, :, 2])
        green_frac = float((g_excess > 0.035).mean())
        red_frac = float((r_excess > 0.08).mean())
        pigment_stats[fname] = {
            "green_pigment_fraction": round(green_frac, 4),
            "red_brown_pigment_fraction": round(red_frac, 4),
        }
        ax.imshow(sub)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Internet Archive (MS 408) 四大主題葉次掃描與礦物顏料分布對照", fontsize=12.5, fontweight="bold", y=0.99)
    fig.savefig(FIG_DIR / "fig02_folio_gallery_ink_analysis.png", bbox_inches="tight")
    plt.close(fig)
    return pigment_stats


if __name__ == "__main__":
    print("Running 01_vision_paleography.py ...")
    ocr_meta = analyze_scandata_and_ocr()
    f1r_vis = analyze_f1r_vision()
    pigments = create_folio_comparison_gallery()

    out = {
        "scandata_and_ocr": ocr_meta,
        "f1r_vision_segmentation": f1r_vis,
        "folio_pigments": pigments,
    }
    out_path = OUT_DIR / "01_vision_metrics.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("Saved figures and metrics successfully.")
