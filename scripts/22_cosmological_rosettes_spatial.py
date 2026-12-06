"""
22_cosmological_rosettes_spatial.py
Phase V - Attack 4:
Spatial Geometry, Astronomical Numerology (12 / 28 / 30 / 36 Sectors),
Compass-Direction Symmetry (f85r2 North/East/South/West), and Nine-Rosettes
6-Page Foldout Map (f85v2 / f86v4 / f86v6 / f86v5 / f86v3) Structural Analysis!

Tests:
1. Astronomical & Cosmological Radial Sector Counts across f67r1..f73v:
   Extracts exact counts of radial/spoke segments (@Ri/@Ro/@L0/@Lz) per diagram to test whether
   the astronomical geometry encodes Western 12-Sign / 36-Decan vs. Medieval 28-Lunar-Mansion
   (Arabic/Latin Astrolabe 'Manzil') vs. 16-Wind Rose systems!
2. Four-Seasons / Four-Compass-Directions Page (f85r2):
   Compares exact word counts, line counts, character entropies, and shared lexemes across the
   North (<!N>), East (<!E>), South (<!S>), and West (<!W>) text blocks!
3. Nine-Rosettes Cosmological Map Foldout (f85v2 / f86v3..6):
   Extracts locus groups (circular rings, inter-rosette causeways, corner vs central rosettes)
   and tests spatial vocabulary symmetry & hub-and-spoke lexical centrality!
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict

import numpy as np

from ivtff_parser import parse_ivtff_file, clean_ivtff_line_text, tokenize_ivtff_text
from importlib import util as import_util

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
OUT_DIR = BASE_DIR / "outputs"

spec16 = import_util.spec_from_file_location("lex16", BASE_DIR / "scripts" / "16_canonical_lexicon_and_isologs.py")
lex16 = import_util.module_from_spec(spec16)
spec16.loader.exec_module(lex16)


def analyze_astronomical_sector_numerology(folios: Dict) -> List[Dict]:
    astro_folios = [f for f in folios.values() if f.section in ("A", "C", "Z")]
    diagrams = []
    for f in astro_folios:
        radial_loci = [loc for loc in f.loci if any(tag in loc.locus_id for tag in ("@R", "+R", "&R", "@L", "&L"))]
        circle_loci = [loc for loc in f.loci if any(tag in loc.locus_id for tag in ("@C", "+C"))]
        if radial_loci or circle_loci:
            n_rad = len(radial_loci)
            # Match known medieval astronomical canons
            canon_match = "非標準/混合分區"
            if n_rad in (28, 29):
                canon_match = "二十八宿月站制 (28 Lunar Mansions / Manzil)"
            elif n_rad == 30:
                canon_match = "黃道單宮 30 度制 (30 Degrees of Sign)"
            elif n_rad == 15:
                canon_match = "半宮 15 度對開制 (Half-Sign 15+15=30 Degrees)"
            elif n_rad in (12, 24):
                canon_match = "十二宮/二十四時辰制 (12 Signs / 24 Hours)"
            elif n_rad in (8, 16, 32):
                canon_match = "中世紀羅盤風向玫瑰制 (8/16-Point Wind Rose)"
            elif n_rad in (17, 18, 36):
                canon_match = "三十六旬星制半環/全環 (18/36 Decans)"

            diagrams.append({
                "folio": f.folio,
                "section": f.section,
                "radial_or_label_sector_count": n_rad,
                "concentric_ring_count": len(circle_loci),
                "total_words": len(f.all_words),
                "astronomical_system_fit": canon_match,
            })
    return diagrams


def analyze_f85r2_four_directions(raw_zl: str, w2lex: Dict[str, str]) -> Dict:
    # Extract <!N>, <!E>, <!S>, <!W> blocks on f85r2
    dir_words = defaultdict(list)
    dir_lines = Counter()
    in_f85r2 = False
    for line in raw_zl.splitlines():
        if line.startswith("<f85r2>"):
            in_f85r2 = True
            continue
        if in_f85r2 and re.match(r"^<f[0-9]+", line) and not line.startswith("<f85r2."):
            break
        if in_f85r2 and line.startswith("<f85r2."):
            m_dir = re.search(r"<!([NESW])>", line)
            if m_dir:
                d = m_dir.group(1)
                body = line.split(">", 1)[1]
                ws, _, _ = tokenize_ivtff_text(clean_ivtff_line_text(body))
                if ws:
                    dir_words[d].extend(ws)
                    dir_lines[d] += 1

    compass_summary = {}
    lex_sets = {}
    for d in ["N", "E", "S", "W"]:
        ws = dir_words[d]
        lxs = [w2lex.get(w, w) for w in ws]
        lex_sets[d] = set(lxs)
        compass_summary[d] = {
            "line_count": dir_lines[d],
            "word_count": len(ws),
            "opening_word": ws[0] if ws else "",
            "closing_word": ws[-1] if ws else "",
            "sample_words": ws[:8],
        }

    # Check Opposite-Axis Symmetry (N<->S, E<->W) vs Adjacent-Axis Overlap
    def jacc(a, b):
        return round(len(a & b) / max(1, len(a | b)), 3)

    ns_jacc = jacc(lex_sets["N"], lex_sets["S"])
    ew_jacc = jacc(lex_sets["E"], lex_sets["W"])
    adj_mean = round(float(np.mean([
        jacc(lex_sets["N"], lex_sets["E"]),
        jacc(lex_sets["E"], lex_sets["S"]),
        jacc(lex_sets["S"], lex_sets["W"]),
        jacc(lex_sets["W"], lex_sets["N"]),
    ])), 3)

    return {
        "directions": compass_summary,
        "opposite_axis_N_S_lexeme_jaccard": ns_jacc,
        "opposite_axis_E_W_lexeme_jaccard": ew_jacc,
        "adjacent_axis_mean_lexeme_jaccard": adj_mean,
    }


def analyze_rosettes_foldout_map(folios: Dict, raw_zl: str, w2lex: Dict[str, str]) -> Dict:
    # Parse <fRos> (the 6-panel Nine-Rosettes cosmological foldout map!) directly from raw_zl,
    # where Zandbergen-Landini tags each label with <!R:idx> for Rosettes 1..9 (3x3 grid:
    # 1=NW, 2=N, 3=NE, 4=W, 5=Center, 6=E, 7=SW, 8=S, 9=SE) plus @Cc circular rings!
    rosette_names = {
        "1": "R1_NW (西北角城池)",
        "2": "R2_N  (正北邊環)",
        "3": "R3_NE (東北角星塔)",
        "4": "R4_W  (正西邊環)",
        "5": "R5_C  (中央主玫瑰核心)",
        "6": "R6_E  (正東邊環)",
        "7": "R7_SW (西南角雲山)",
        "8": "R8_S  (正南邊環)",
        "9": "R9_SE (東南角拱橋)",
    }
    grid_words = defaultdict(list)
    ring_loci = []
    fros_all_words = []
    fros_label_words = []
    fros_ring_words = []
    fros_para_words = []

    in_fros = False
    current_rosette = None
    for line in raw_zl.splitlines():
        if line.startswith("<fRos>"):
            in_fros = True
            continue
        if in_fros and line.startswith("<f") and not line.startswith("<fRos."):
            break
        if in_fros and line.startswith("<fRos."):
            head, body = line.split(">", 1)
            m_grid = re.search(r"<!([1-9]):([0-9]+)>", body)
            ws, _, _ = tokenize_ivtff_text(clean_ivtff_line_text(body))
            if not ws:
                continue
            fros_all_words.extend(ws)
            if ",@Cc" in head or ",+Cc" in head:
                fros_ring_words.extend(ws)
                ring_loci.append({"head": head + ">", "word_count": len(ws), "sample": ws[:6]})
                if current_rosette:
                    grid_words[current_rosette].extend(ws)
            elif ",@P" in head or ",+P" in head:
                fros_para_words.extend(ws)
                if m_grid:
                    current_rosette = m_grid.group(1)
                    grid_words[current_rosette].extend(ws)
            else:
                fros_label_words.extend(ws)
                if m_grid:
                    current_rosette = m_grid.group(1)
                    grid_words[current_rosette].extend(ws)

    # Compute 3x3 Rosette lexical stats & Corner vs Cardinal vs Center network similarity
    grid_summary = {}
    grid_lex_sets = {}
    for r_id in [str(i) for i in range(1, 10)]:
        ws = grid_words[r_id]
        lxs = [w2lex.get(w, w) for w in ws]
        grid_lex_sets[r_id] = set(lxs)
        grid_summary[r_id] = {
            "name": rosette_names[r_id],
            "word_count": len(ws),
            "unique_lexemes": len(set(lxs)),
            "o_initial_pct": round(sum(1 for w in ws if w.startswith("o")) / max(1, len(ws)) * 100, 2),
            "qo_initial_pct": round(sum(1 for w in ws if w.startswith("qo")) / max(1, len(ws)) * 100, 2),
        }

    def jacc(a, b):
        return len(a & b) / max(1, len(a | b))

    corners = ["1", "3", "7", "9"]
    cardinals = ["2", "4", "6", "8"]
    center_to_periph = float(np.mean([jacc(grid_lex_sets["5"], grid_lex_sets[r]) for r in corners + cardinals if grid_lex_sets[r]]))
    corner_pairs = [jacc(grid_lex_sets[a], grid_lex_sets[b]) for i, a in enumerate(corners) for b in corners[i + 1:] if grid_lex_sets[a] and grid_lex_sets[b]]
    cardinal_pairs = [jacc(grid_lex_sets[a], grid_lex_sets[b]) for i, a in enumerate(cardinals) for b in cardinals[i + 1:] if grid_lex_sets[a] and grid_lex_sets[b]]

    rosette_fids = [fid for fid in folios if fid.startswith(("f85", "f86"))]
    rosette_stats = {
        "fRos": {
            "section": "C",
            "currier_lang": "B",
            "hand": "4",
            "word_count": len(fros_all_words),
            "label_count": len(fros_label_words),
            "ring_word_count": len(fros_ring_words),
            "para_word_count": len(fros_para_words),
            "qo_pct_overall": round(sum(1 for w in fros_all_words if w.startswith("qo")) / max(1, len(fros_all_words)) * 100, 2),
            "qo_pct_labels": round(sum(1 for w in fros_label_words if w.startswith("qo")) / max(1, len(fros_label_words)) * 100, 2),
            "qo_pct_paragraphs": round(sum(1 for w in fros_para_words if w.startswith("qo")) / max(1, len(fros_para_words)) * 100, 2),
            "o_pct_labels": round(sum(1 for w in fros_label_words if w.startswith("o")) / max(1, len(fros_label_words)) * 100, 2),
            "edy_pct": round(sum(1 for w in fros_all_words if w.endswith("edy")) / max(1, len(fros_all_words)) * 100, 2),
        }
    }
    for fid in rosette_fids:
        f = folios[fid]
        rosette_stats[fid] = {
            "section": f.section,
            "currier_lang": f.currier_lang,
            "hand": f.hand,
            "loci_count": len(f.loci),
            "word_count": len(f.all_words),
            "label_count": len(f.label_words),
            "qo_pct": round(sum(1 for w in f.all_words if w.startswith("qo")) / max(1, len(f.all_words)) * 100, 2),
            "edy_pct": round(sum(1 for w in f.all_words if w.endswith("edy")) / max(1, len(f.all_words)) * 100, 2),
        }

    return {
        "rosette_and_adjacent_foldout_folios": rosette_stats,
        "fRos_nine_rosettes_grid": grid_summary,
        "fRos_circular_rings_count": len(ring_loci),
        "center_to_peripheral_lexeme_jaccard": round(center_to_periph, 4),
        "corner_to_corner_lexeme_jaccard": round(float(np.mean(corner_pairs)) if corner_pairs else 0.0, 4),
        "cardinal_to_cardinal_lexeme_jaccard": round(float(np.mean(cardinal_pairs)) if cardinal_pairs else 0.0, 4),
    }


def main():
    print("Running 22_cosmological_rosettes_spatial.py ...")
    zl_path = CORPUS_DIR / "ZL3b-n.txt"
    raw_zl = zl_path.read_text(encoding="utf-8", errors="replace")
    folios = parse_ivtff_file(zl_path)
    _, w2lex = lex16.build_canonical_lexicon(folios, n_lexemes=300)

    astro_num = analyze_astronomical_sector_numerology(folios)
    f85r2_sym = analyze_f85r2_four_directions(raw_zl, w2lex)
    rosettes = analyze_rosettes_foldout_map(folios, raw_zl, w2lex)

    canon_tally = Counter(d["astronomical_system_fit"] for d in astro_num)
    print("\n=== 1. Astronomical Radial Sector Numerology ===")
    for k, v in canon_tally.most_common():
        print(f"  {k:<48}: {v} diagrams")
    for d in astro_num[:10]:
        print(f"    {d['folio']:<7} ({d['section']}): radial/labels={d['radial_or_label_sector_count']:>2}, rings={d['concentric_ring_count']} -> {d['astronomical_system_fit']}")

    print("\n=== 2. Four-Compass-Directions Symmetry (f85r2) ===")
    for d, info in f85r2_sym["directions"].items():
        print(f"  Direction {d}: lines={info['line_count']}, words={info['word_count']}, open={info['opening_word']}, close={info['closing_word']}")
    print(f"  N<->S Jaccard={f85r2_sym['opposite_axis_N_S_lexeme_jaccard']}, E<->W Jaccard={f85r2_sym['opposite_axis_E_W_lexeme_jaccard']}, Adjacent Mean={f85r2_sym['adjacent_axis_mean_lexeme_jaccard']}")

    print("\n=== 3. Rosettes Foldout Sheet Summary (<fRos> + f85/f86) ===")
    for fid, st in rosettes["rosette_and_adjacent_foldout_folios"].items():
        qo_val = st.get("qo_pct", st.get("qo_pct_overall", 0.0))
        print(f"  {fid:<8}: words={st['word_count']:>4}, labels={st['label_count']:>3}, qo%={qo_val:>5.2f}%, -edy%={st['edy_pct']:>5.2f}%")
    fros_st = rosettes["rosette_and_adjacent_foldout_folios"]["fRos"]
    print(f"  [fRos split]: labels qo%={fros_st['qo_pct_labels']}% (o%={fros_st['o_pct_labels']}%), paragraphs qo%={fros_st['qo_pct_paragraphs']}%")
    print(f"  [fRos 3x3 Grid Jaccard]: Center<->Periph={rosettes['center_to_peripheral_lexeme_jaccard']}, Corner<->Corner={rosettes['corner_to_corner_lexeme_jaccard']}, Cardinal<->Cardinal={rosettes['cardinal_to_cardinal_lexeme_jaccard']}")
    for r_id, g in rosettes["fRos_nine_rosettes_grid"].items():
        print(f"    Rosette {r_id} ({g['name']}): words={g['word_count']:>3}, lexemes={g['unique_lexemes']:>3}, o%={g['o_initial_pct']:>5.1f}%, qo%={g['qo_initial_pct']:>4.1f}%")

    out_json = {
        "astronomical_numerology": astro_num,
        "astronomical_system_counts": dict(canon_tally),
        "f85r2_four_directions_symmetry": f85r2_sym,
        "rosettes_foldout_analysis": rosettes,
    }
    (OUT_DIR / "22_cosmological_rosettes_spatial.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved 22_cosmological_rosettes_spatial.json")


if __name__ == "__main__":
    main()
