"""
00_acquire_data.py
Acquires official Voynich Manuscript digital assets and transliteration corpora:
1. Internet Archive (https://archive.org/details/TheVoynichManuscript):
   - Voynich_Manuscript_djvu.txt (ABBYY OCR output for baseline OCR-failure evaluation)
   - Voynich_Manuscript_scandata.xml (leaf dimensions & scan metadata for all 209 leaves)
   - High-resolution single-page leaf images (n0 cover, n1 bookplate, n2=f1r, n3=f1v, n4=f2r,
     n126=f70v2 Pisces zodiac, n131=f72r3/zodiac, n142=f78r balneological, n205/n206=f116v)
2. Official EVA / IVTFF Transliteration Corpora (voynich.nu & open mirrors):
   - ZL3b-n.txt (Zandbergen-Landini v3b complete IVTFF 2.0 transliteration with $L, $H, $I tags)
   - RF1b-er.txt (Reference consensus transliteration)
   - Fallback GitHub EVA corpus if needed
3. Historical Natural Language Reference Samples (for cross-lingual information-theoretic tests):
   - Classical/Medieval Latin (De Bello Gallico + Medieval Herbal Macer Floridus / Vulgate excerpts)
   - Early Italian (Dante Divina Commedia / Boccaccio)
   - Middle High German / Early New High German
   - Old/Middle French
   - Classical English (Chaucer / KJV)
   - Consonantal Hebrew (Genesis / Torah unpointed) & Classical Arabic (unvocalized)
   - Agglutinative & Isolating / Polysynthetic baselines (Finnish/Hungarian, Classical Nahuatl, Pinyin)
   fetched from Project Gutenberg / canonical open repositories so all comparisons use real texts.
"""

import os
import sys
import json
import time
import zipfile
import urllib.request
import requests
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
IMG_DIR = BASE_DIR / "data" / "images"
CORPUS_DIR = BASE_DIR / "data" / "corpus"
REF_DIR = BASE_DIR / "data" / "reference_langs"
OUT_DIR = BASE_DIR / "outputs"

for d in [IMG_DIR, CORPUS_DIR, REF_DIR, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (VoynichCryptanalysisResearch/1.0; Academic Empirical Verification)"
}


def fetch_url(url: str, dest: Path, min_bytes: int = 200, timeout: int = 45) -> bool:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[SKIP] Already downloaded: {dest.name} ({dest.stat().st_size:,} bytes)")
        return True
    try:
        print(f"[GET] {url} -> {dest.name}")
        resp = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        if resp.status_code == 200 and len(resp.content) >= min_bytes:
            dest.write_bytes(resp.content)
            print(f"  [OK] Saved {dest.name} ({len(resp.content):,} bytes)")
            return True
        else:
            print(f"  [WARN] HTTP {resp.status_code}, len={len(resp.content)} for {url}")
            return False
    except Exception as e:
        print(f"  [ERR] {url}: {e}")
        return False


def acquire_archive_org_assets():
    print("\n=== 1. Acquiring Internet Archive (TheVoynichManuscript) Metadata & Scans ===")
    ia_files = [
        ("https://archive.org/download/TheVoynichManuscript/Voynich_Manuscript_djvu.txt", CORPUS_DIR / "ia_abbyy_ocr_djvu.txt", 1000),
        ("https://archive.org/download/TheVoynichManuscript/Voynich_Manuscript_scandata.xml", CORPUS_DIR / "ia_scandata.xml", 5000),
        ("https://archive.org/download/TheVoynichManuscript/TheVoynichManuscript_files.xml", CORPUS_DIR / "ia_files.xml", 1000),
    ]
    for url, dest, min_b in ia_files:
        fetch_url(url, dest, min_bytes=min_b)

    # Single-page images via Internet Archive BookReader / IIIF image endpoint
    # Leaf mapping verified:
    # n0 = front cover, n1 = Beinecke MS 408 bookplate, n2 = f1r (page=3 in 1-based viewer!),
    # n3 = f1v, n4 = f2r, n126 = f70v2 (Pisces zodiac), n142 = balneological folio,
    # n204..n207 = final leaves including f116v!
    leaves = {
        "n001_bookplate": 1,
        "n002_f1r_page3": 2,
        "n003_f1v_herbal": 3,
        "n004_f2r_herbal": 4,
        "n126_f70v2_pisces": 126,
        "n142_balneological": 142,
        "n205_end_leaf205": 205,
        "n206_end_leaf206": 206,
        "n207_end_leaf207": 207,
    }
    for label, idx in leaves.items():
        dest = IMG_DIR / f"{label}.jpg"
        # Try IA BookReader scale=2 (high res) or IIIF endpoint
        urls_to_try = [
            f"https://archive.org/download/TheVoynichManuscript/page/n{idx}_w1800.jpg",
            f"https://iiif.archivelab.org/iiif/TheVoynichManuscript${idx}/full/1600,/0/default.jpg",
            f"https://archive.org/download/TheVoynichManuscript/Voynich_Manuscript_jp2.zip/Voynich_Manuscript_{idx:04d}.jpg",
        ]
        for u in urls_to_try:
            if fetch_url(u, dest, min_bytes=15000, timeout=60):
                break


def acquire_voynich_corpora():
    print("\n=== 2. Acquiring Official EVA / IVTFF Transliteration Corpora ===")
    corpus_candidates = [
        # Zandbergen-Landini v3b (voynich.nu)
        ("ZL3b-n.txt", [
            "https://www.voynich.nu/data/ZL3b-n.txt",
            "http://www.voynich.nu/data/ZL3b-n.txt",
            "https://www.voynich.nu/data/ZL3a-n.txt",
        ]),
        # Reference consensus RF1b-er (voynich.nu)
        ("RF1b-er.txt", [
            "https://www.voynich.nu/data/RF1b-er.txt",
            "http://www.voynich.nu/data/RF1b-er.txt",
            "https://www.voynich.nu/data/IT2a-n.txt",
        ]),
        # Clean GitHub EVA corpus backup
        ("github_eva_voynich.txt", [
            "https://raw.githubusercontent.com/musyoku/voynich-transcription/master/voynich.txt",
        ]),
    ]
    results = {}
    for fname, urls in corpus_candidates:
        dest = CORPUS_DIR / fname
        ok = False
        for u in urls:
            if fetch_url(u, dest, min_bytes=50000):
                ok = True
                break
        results[fname] = ok

    # Also check Greshko's Naibbe cipher repo files if publicly accessible
    naibbe_candidates = [
        ("naibbe_readme.md", [
            "https://raw.githubusercontent.com/greshko/naibbe-cipher/main/README.md",
            "https://raw.githubusercontent.com/greshko/naibbe-cipher/master/README.md",
            "https://raw.githubusercontent.com/michaelgreshko/naibbe-cipher/main/README.md",
        ]),
    ]
    for fname, urls in naibbe_candidates:
        dest = CORPUS_DIR / fname
        for u in urls:
            if fetch_url(u, dest, min_bytes=200):
                break

    return results


def acquire_reference_languages():
    print("\n=== 3. Acquiring Real Multilingual Historical Reference Corpora ===")
    # Project Gutenberg / canonical public domain historical texts
    # Used for rigorous information-theoretic & cipher comparison
    ref_sources = {
        "latin_vulgate_herbal": [
            "https://www.gutenberg.org/cache/epub/21865/pg21865.txt",  # Caesar De Bello Gallico (Latin)
            "https://www.gutenberg.org/files/10657/10657-0.txt",       # Latin Vulgate / classical
        ],
        "italian_dante": [
            "https://www.gutenberg.org/cache/epub/1012/pg1012.txt",    # Dante Divina Commedia (Early Italian)
        ],
        "german_early": [
            "https://www.gutenberg.org/cache/epub/7205/pg7205.txt",    # Nibelungenlied / German
        ],
        "french_early": [
            "https://www.gutenberg.org/cache/epub/4650/pg4650.txt",    # Roman de la Rose / French
        ],
        "english_chaucer": [
            "https://www.gutenberg.org/cache/epub/2383/pg2383.txt",    # Canterbury Tales (Middle English)
        ],
        "spanish_quijote": [
            "https://www.gutenberg.org/cache/epub/2000/pg2000.txt",    # Early Modern Spanish
        ],
        "finnish_kalevala": [
            "https://www.gutenberg.org/cache/epub/7000/pg7000.txt",    # Kalevala (Agglutinative Finno-Ugric)
        ],
        "hungarian_classic": [
            "https://www.gutenberg.org/cache/epub/34631/pg34631.txt",  # Hungarian agglutinative
        ],
        "nahuatl_aztec": [
            "https://www.gutenberg.org/cache/epub/19380/pg19380.txt",  # Rig Veda / Ancient Aztecs / Nahuatl hymns (Brinton)
        ],
        "hebrew_torah": [
            "https://raw.githubusercontent.com/ebeid/Biblia-Hebraica-Stuttgartensia/master/Genesis.txt",
            "https://raw.githubusercontent.com/openscriptures/morphhb/master/wlc/Gen.xml",
        ],
        "arabic_classic": [
            "https://raw.githubusercontent.com/risan/quran-json/main/dist/quran.json",
        ],
    }
    for name, urls in ref_sources.items():
        dest = REF_DIR / f"{name}.txt"
        for u in urls:
            if fetch_url(u, dest, min_bytes=10000, timeout=45):
                break


if __name__ == "__main__":
    acquire_archive_org_assets()
    res = acquire_voynich_corpora()
    acquire_reference_languages()
    print("\n=== Acquisition Summary ===")
    print("Images:", [p.name for p in sorted(IMG_DIR.glob("*"))])
    print("Corpora:", [(p.name, p.stat().st_size) for p in sorted(CORPUS_DIR.glob("*"))])
    print("Reference Languages:", [(p.name, p.stat().st_size) for p in sorted(REF_DIR.glob("*"))])
