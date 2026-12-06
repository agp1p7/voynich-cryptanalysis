"""
14_source_text_fingerprinting.py
Phase IV - Breakthrough 1:
Cipher-Invariant Source-Text & Genre Fingerprinting against Authentic Medieval /
Renaissance / Classical Latin Medical, Herbal, and Recipe Corpora!

Acquires 4 new authentic Latin domain corpora:
1. Macer Floridus - De Viribus Herbarum (11th-c. Medieval Latin Herbal, Internet Archive)
2. Apicius - De Re Coquinaria Books I-X (Pure Latin Short Formulary Recipes, CLTK Latin Library)
3. Petrarch - Invective contra medicum (14th-c. Northern Italian Medical/Scholastic Latin, CLTK)
4. Pliny the Elder - Naturalis Historia (Latin Natural Philosophy Encyclopedia, CLTK)
Plus Classical Epic Poetry Control (Virgil Aeneidos).

Tests BOTH:
- Direct 1-to-1 Lexical Scale (if 1 Voynich token = 1 plaintext word)
- Verbose Homophonic Cipher Scale (encrypting each candidate with Greshko's Naibbe cipher,
  measuring exact token expansion ratio ~3.8x, paragraph length Wasserstein distance against
  Voynich's 322 Starred Recipes & 113 Herbal folios, adjacent-entry Jaccard overlap, and
  Distributional Super-Token transition spectrum distance!).
"""

import json
import math
import random
import re
import requests
from collections import Counter
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
from scipy.stats import wasserstein_distance, ks_2samp

from ivtff_parser import parse_ivtff_file
from importlib import util as import_util

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
REF_DIR = BASE_DIR / "data" / "reference_langs"
HIST_DIR = BASE_DIR / "data" / "historical_candidates"
OUT_DIR = BASE_DIR / "outputs"
HIST_DIR.mkdir(parents=True, exist_ok=True)

spec02 = import_util.spec_from_file_location("info02", BASE_DIR / "scripts" / "02_info_theory_linguistics.py")
info02 = import_util.module_from_spec(spec02)
spec02.loader.exec_module(info02)

spec03 = import_util.spec_from_file_location("crypt03", BASE_DIR / "scripts" / "03_cryptanalysis_attacks.py")
crypt03 = import_util.module_from_spec(spec03)
spec03.loader.exec_module(crypt03)

spec10 = import_util.spec_from_file_location("homo10", BASE_DIR / "scripts" / "10_homophone_clustering.py")
homo10 = import_util.module_from_spec(spec10)
spec10.loader.exec_module(homo10)


def fetch_historical_latin_candidates() -> Dict[str, str]:
    texts = {}

    # 1. Macer Floridus - De Viribus Herbarum
    p_macer = HIST_DIR / "macer_floridus_herbal.txt"
    if not p_macer.exists():
        r = requests.get("https://archive.org/download/deviribusherbaru00mace/deviribusherbaru00mace_djvu.txt", timeout=35)
        if r.status_code == 200:
            p_macer.write_text(r.text, encoding="utf-8")
    if p_macer.exists():
        raw_m = p_macer.read_text(encoding="utf-8", errors="replace")
        # Extract central Latin hexameter herbal body (skip German/Latin front preface)
        pos = raw_m.find("Herbarum")
        texts["Macer Floridus: De Viribus Herbarum (11th-c. Herbal)"] = raw_m[max(0, pos):max(0, pos) + 220000]

    # 2. Apicius - De Re Coquinaria (Pure Latin Recipes from CLTK apicius folder)
    p_apic = HIST_DIR / "apicius_latin_recipes.txt"
    if not p_apic.exists():
        api_r = requests.get("https://api.github.com/repos/cltk/lat_text_latin_library/contents/apicius", timeout=20)
        chunks = []
        if api_r.status_code == 200:
            for item in api_r.json():
                if item["name"].endswith(".txt"):
                    tr = requests.get(item["download_url"], timeout=20)
                    if tr.status_code == 200:
                        chunks.append(tr.text)
        if chunks:
            p_apic.write_text("\n\n".join(chunks), encoding="utf-8")
    if p_apic.exists():
        texts["Apicius: De Re Coquinaria (Latin Short Recipes)"] = p_apic.read_text(encoding="utf-8", errors="replace")

    # 3. Petrarch - Invective contra medicum (14th-c. Northern Italian Medical Treatise)
    p_pet = HIST_DIR / "petrarch_contra_medicum.txt"
    if not p_pet.exists():
        tr = requests.get("https://raw.githubusercontent.com/cltk/lat_text_latin_library/master/petrarchmedicus.txt", timeout=25)
        if tr.status_code == 200:
            p_pet.write_text(tr.text, encoding="utf-8")
    if p_pet.exists():
        texts["Petrarch: Contra Medicum (14th-c. N. Italian Medical)"] = p_pet.read_text(encoding="utf-8", errors="replace")

    # 4. Pliny - Naturalis Historia
    p_plin = HIST_DIR / "pliny_naturalis_historia.txt"
    if not p_plin.exists():
        chunks = []
        for bk in ["pliny.nh2.txt", "pliny.nh3.txt", "pliny.nh4.txt"]:
            tr = requests.get(f"https://raw.githubusercontent.com/cltk/lat_text_latin_library/master/{bk}", timeout=25)
            if tr.status_code == 200:
                chunks.append(tr.text)
        if chunks:
            p_plin.write_text("\n\n".join(chunks), encoding="utf-8")
    if p_plin.exists():
        texts["Pliny: Naturalis Historia (Latin Encyclopedia)"] = p_plin.read_text(encoding="utf-8", errors="replace")

    # 5. Virgil - Aeneidos (Epic Verse Control)
    p_virg = REF_DIR / "latin_vulgate_herbal.txt"
    if p_virg.exists():
        texts["Virgil: Aeneidos (Classical Epic Control)"] = info02.strip_gutenberg_boilerplate(p_virg.read_text(encoding="utf-8", errors="replace"))

    return texts


def extract_clean_paragraphs(raw: str, min_words: int = 5, max_words: int = 250) -> List[List[str]]:
    # Split on blank lines or numbered recipe headers
    blocks = re.split(r"\n\s*\n|(?:^|\n)\s*(?:[IVXLCDM]+\.|\[?\d+\]?\.?)\s+", raw)
    paras = []
    for bl in blocks:
        # Keep pure Latin alphabetic words >= 2 chars (filters out OCR page numbers/footnotes)
        words = [w.lower() for w in re.findall(r"[A-Za-z]{2,22}", bl)]
        # Filter out blocks with German/English editorial words if any in 1832 edition
        if any(bad in words for bad in ("und", "der", "die", "das", "edizione", "chapter")):
            continue
        if min_words <= len(words) <= max_words:
            paras.append(words)
    return paras


def super_transition_spectrum(words: List[str], n_clusters: int = 120) -> np.ndarray:
    sub = words[:12000]
    w2c, _ = homo10.build_distributional_clusters(sub, n_clusters=n_clusters, min_freq=3, seed=42)
    seq = [w2c[w] for w in sub]
    K = n_clusters
    T = np.zeros((K, K), dtype=np.float64)
    for a, b in zip(seq[:-1], seq[1:]):
        if a != b:
            T[a, b] += 1.0
    T /= (T.sum(axis=1, keepdims=True) + 1e-9)
    svals = np.linalg.svd(T, compute_uv=False)
    return np.sort(svals)[::-1][:30]


def adjacent_entry_jaccard(paras: List[List[str]]) -> float:
    if len(paras) < 5:
        return 0.0
    vals = []
    for i in range(min(200, len(paras) - 1)):
        sa, sb = set(paras[i]), set(paras[i + 1])
        if sa or sb:
            vals.append(len(sa & sb) / len(sa | sb))
    return round(float(np.mean(vals)) * 100, 3) if vals else 0.0


def main():
    print("Running 14_source_text_fingerprinting.py ...")
    zl_folios = parse_ivtff_file(CORPUS_DIR / "ZL3b-n.txt")

    # Extract Real Voynich Starred Recipe paragraphs & Herbal A folio word blocks
    vms_recipe_paras = []
    for f in zl_folios.values():
        if f.section == "S":
            cur = []
            for loc in f.loci:
                if loc.locus_type == "P" and loc.words_strict:
                    if (("@P" in loc.locus_id) or ("<%" in loc.raw_text)) and cur:
                        vms_recipe_paras.append(cur)
                        cur = []
                    cur.extend(loc.words_strict)
                    if "<$>" in loc.raw_text and cur:
                        vms_recipe_paras.append(cur)
                        cur = []
            if cur:
                vms_recipe_paras.append(cur)

    vms_herbal_folio_blocks = [f.paragraph_words for f in zl_folios.values() if f.section == "H" and len(f.paragraph_words) >= 25]
    vms_recipe_words = [w for p in vms_recipe_paras for w in p]
    vms_currier_b_words = [w for f in zl_folios.values() if f.currier_lang == "B" for w in f.paragraph_words][:12000]

    vms_rec_lens = [len(p) for p in vms_recipe_paras]
    vms_herb_lens = [len(p) for p in vms_herbal_folio_blocks]
    vms_spec_rec = super_transition_spectrum(vms_recipe_words, n_clusters=100)
    vms_spec_cb = super_transition_spectrum(vms_currier_b_words, n_clusters=100)

    print(f"VMS Starred Recipes: n={len(vms_recipe_paras)}, mean_len={np.mean(vms_rec_lens):.1f}w, adj_jaccard={adjacent_entry_jaccard(vms_recipe_paras)}%")
    print(f"VMS Herbal Folios:   n={len(vms_herbal_folio_blocks)}, mean_len={np.mean(vms_herb_lens):.1f}w, adj_jaccard={adjacent_entry_jaccard(vms_herbal_folio_blocks)}%")

    # Load Naibbe encoder once to measure exact cipher expansion & super-spectrum on each historical candidate!
    naibbe_dir = CORPUS_DIR / "naibbe"
    import pandas as pd
    glyph_df = pd.read_csv(naibbe_dir / "references" / "naibbe_tables.csv")
    naibbe_src = (naibbe_dir / "naibbe.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]
    naibbe_src = naibbe_src.replace(
        'glyph_df = pd.read_csv("references/naibbe_tables.csv")',
        f'glyph_df = pd.read_csv(r"{naibbe_dir / "references" / "naibbe_tables.csv"}")'
    )
    ns = {}
    exec(naibbe_src, ns)

    candidates = fetch_historical_latin_candidates()
    results = []

    for cname, raw_txt in candidates.items():
        paras = extract_clean_paragraphs(raw_txt, min_words=5, max_words=220)
        flat_plain = [w for p in paras for w in p][:15000]
        if len(flat_plain) < 2500:
            print(f"[SKIP] {cname} too short ({len(flat_plain)} words)")
            continue

        raw_lens = [len(p) for p in paras[:350]]

        # Encrypt each paragraph individually via Naibbe to measure encrypted paragraph lengths & cipher stream!
        ns["random"].seed(2026)
        enc_paras = []
        for p in paras[:350]:
            cl = ns["clean_line"](" ".join(p))
            if cl:
                enc_toks = [re.sub(r"[^a-z]", "", t.lower()) for t in ns["encrypt_naibbe"](cl, ns["naibbe_tables"], ns["placeholder_to_glyph"], use_78=False)]
                enc_toks = [t for t in enc_toks if t]
                if enc_toks:
                    enc_paras.append(enc_toks)

        enc_flat = [w for p in enc_paras for w in p][:12000]
        enc_lens = [len(p) for p in enc_paras]
        expansion_ratio = sum(enc_lens) / max(1, sum(raw_lens[:len(enc_lens)]))

        # Wasserstein-1 distance on paragraph length distribution vs VMS Starred Recipes (mean 31.9w) & VMS Herbal (mean 89w)
        w1_raw_vs_recipes = float(wasserstein_distance(raw_lens, vms_rec_lens))
        w1_enc_vs_recipes = float(wasserstein_distance(enc_lens, vms_rec_lens))
        w1_enc_vs_herbal = float(wasserstein_distance(enc_lens, vms_herb_lens))

        # Super-token transition spectrum distance vs VMS Starred Recipes & Currier B
        cand_spec = super_transition_spectrum(enc_flat, n_clusters=100) if len(enc_flat) >= 3000 else super_transition_spectrum(flat_plain, n_clusters=100)
        spec_dist_rec = float(np.linalg.norm(cand_spec - vms_spec_rec))
        spec_dist_cb = float(np.linalg.norm(cand_spec - vms_spec_cb))

        rec = {
            "candidate_source": cname,
            "paragraphs_parsed": len(paras),
            "plain_words_analyzed": len(flat_plain),
            "plain_mean_para_words": round(float(np.mean(raw_lens)), 2),
            "naibbe_expansion_factor": round(expansion_ratio, 3),
            "naibbe_encrypted_mean_para_words": round(float(np.mean(enc_lens)), 2),
            "plain_adj_entry_jaccard_pct": adjacent_entry_jaccard(paras),
            "encrypted_adj_entry_jaccard_pct": adjacent_entry_jaccard(enc_paras),
            "wasserstein_dist_plain_vs_VMS_recipes": round(w1_raw_vs_recipes, 2),
            "wasserstein_dist_encrypted_vs_VMS_recipes": round(w1_enc_vs_recipes, 2),
            "wasserstein_dist_encrypted_vs_VMS_herbal": round(w1_enc_vs_herbal, 2),
            "super_spectrum_L2_dist_vs_VMS_recipes": round(spec_dist_rec, 4),
            "super_spectrum_L2_dist_vs_VMS_currierB": round(spec_dist_cb, 4),
        }
        results.append(rec)
        print(
            f"  {cname:<52} | PlainLen={rec['plain_mean_para_words']:>5.1f}w | EncLen={rec['naibbe_encrypted_mean_para_words']:>5.1f}w | "
            f"W1(Rec,Raw)={rec['wasserstein_dist_plain_vs_VMS_recipes']:>5.1f} | W1(Rec,Enc)={rec['wasserstein_dist_encrypted_vs_VMS_recipes']:>5.1f} | "
            f"SpecDist={rec['super_spectrum_L2_dist_vs_VMS_recipes']:.4f}"
        )

    out_data = {
        "voynich_targets": {
            "starred_recipes_count": len(vms_recipe_paras),
            "starred_recipes_mean_words": round(float(np.mean(vms_rec_lens)), 2),
            "starred_recipes_adj_jaccard_pct": adjacent_entry_jaccard(vms_recipe_paras),
            "herbal_folios_count": len(vms_herbal_folio_blocks),
            "herbal_folios_mean_words": round(float(np.mean(vms_herb_lens)), 2),
            "herbal_folios_adj_jaccard_pct": adjacent_entry_jaccard(vms_herbal_folio_blocks),
        },
        "historical_candidates": results,
    }
    (OUT_DIR / "14_source_text_fingerprinting.json").write_text(
        json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved 14_source_text_fingerprinting.json")


if __name__ == "__main__":
    main()
