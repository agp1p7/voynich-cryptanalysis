# Voynich Manuscript Empirical Cryptanalysis Workbench (Beinecke MS 408)

[![Interactive Workbench](https://img.shields.io/badge/Live_Demo-Interactive_Cryptanalysis_Workbench-2563eb?style=for-the-badge)](https://agp1p7.github.io/voynich-cryptanalysis/)
[![Full Research Monograph](https://img.shields.io/badge/Paper-Full_Empirical_Report-059669?style=for-the-badge)](docs/REPORT.md)
[![Canonical Lexicon](https://img.shields.io/badge/Dataset-300_Canonical_Lexemes_CSV-7c3aed?style=for-the-badge)](outputs/16_voynich_canonical_lexicon_300.csv)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=for-the-badge)](LICENSE)

A rigorous, zero-hype computational cryptanalysis, quantitative linguistics, and computer-vision investigation of the **Voynich Manuscript** (Yale Beinecke Rare Book and Manuscript Library MS 408; 1404–1438 CE AMS $^{14}\text{C}$). Across **25 reproducible Python modules**, **23 structured JSON/CSV empirical outputs**, and **12 publication-grade figures**, every hypothesis is tested against **known-plaintext positive controls** and **Monte Carlo / Benjamini-Hochberg FDR null models** — strictly without fabricating unverified translations.

> **Interactive Web Workbench**: Explore real-time EVA entropy & DAG slot parsing, simulate the `Naibbe` / `VMS-Ergo6` homophonic ciphers in-browser, test anagram illusions, inspect the 300 Canonical Lexemes (`VL-001`–`VL-300`) & 423 in-situ homophone equations, and browse all 12 figures at **[https://agp1p7.github.io/voynich-cryptanalysis/](https://agp1p7.github.io/voynich-cryptanalysis/)**.

---

## Key Empirical Findings & Six Core Breakthroughs

1. **Awakening Hidden Syntax Behind Zero Surface Repetition (`10`, `16`)**: Compressing 8,030 surface word types into **300 distributional Canonical Lexemes** ([`16_voynich_canonical_lexicon_300.csv`](outputs/16_voynich_canonical_lexicon_300.csv)) awakens **77 repeated four-lexeme formulas** ($z_4 = +5.54, p < 10^{-7}$; matching genuine homophonic ciphertext $z_4 = +6.47$ and refuting Timm-Schinner self-citation $z_4 = +1.91$) and uncovers **157 cross-folio Homophonic Isolog line pairs** sharing up to **87.5% underlying lexeme sequences** (e.g., Balneological `f76v.11` $\leftrightarrow$ Starred Recipe `f108v.35`).
2. **423 In-Situ Homophone Equations & Rank-6 Sub-Table Curve (`11`, `19`)**: Needleman-Wunsch alignment across 155 parallel isologs extracts **423 direct in-situ substitutions**: $46.6\%$ full suppletive sub-table homophones (`qokal <-> qol` 13x, `lchedy <-> qokeey` 5x), $18.0\%$ prefix shifts, $15.1\%$ minim/loop free variants (`qokedy <-> qokeedy` 14x), and $11.8\%$ bench/gallows swaps (`chedy <-> shedy` 24x). Clitic-merged `Prefix x Suffix` SVD reaches **$91.1\%\text{–}97.5\%$ cumulative $R^2$ at rank $k = 6$**, matching a 6-subtable cipher ($94.6\%$) rather than natural stem inflection ($70.0\%$).
3. **`VMS-Ergo6` Single-Sheet Wooden-Ruler Prototype (`17`)**: Overcomes both major limitations of Greshko's (2025, *Cryptologia*) dice-and-cards Naibbe cipher (which inflates short Latin recipes $3.74\times$ to $102.8$ words and collapses topical clustering). Using a single 6-row tachygraphic sheet and mapping proclitic function words (`et, in, ad, de, cum, non`) to `qo-`, `VMS-Ergo6` reproduces $V = 4,310$, $H_1 = 3.75\text{ bits}$, $h_2 = 2.28\text{ bits}$, recipe length **$35.0$ words** (Voynich $39.9$), $20\times$ higher `TopicMI`, and zero-prop scribal ergonomics.
4. **Intra-Sheet Syntactic `qo-` Switch on the Nine-Rosettes Foldout `<fRos>` (`22`)**: On a single physical vellum sheet (`<fRos>`, Scribe 4), 168 standalone map labels carry **`0.60%` `qo-`** (`61.90%` `o-`), while embedded short prose blocks on the exact same sheet rebound to **`11.76%` `qo-`** (`15.30%–17.96%` on reverse panels `f86v3`/`f86v6`) — proving `qo-` is a syntactic clause-linking proclitic and `o-` is a bare nominal citation marker.
5. **Pre-1501 Romance Vernacular Clitic Orthography & 28 Lunar Mansions (`21`, `22`)**: Because Pietro Bembo and Aldus Manutius introduced the apostrophe (`'`) in Venice in **1501** (~80 years after the Voynich vellum), Northern Italian (Venetian, Friulian) and Occitan-Catalan elided proclitics (`l', d', s', qu'`, $3.36\%\text{–}6.65\%$ vs. $0.00\%$ in Classical Latin) naturally produce **$3.28\%\text{–}5.73\%$ split-compounds** before 1501 (vs. Classical Latin $0.51\%$; Voynich $6.43\%$), converging with the Occitan-Catalan Zodiac month glosses (`Abril, Iony, Iollet, Augst`) and **4 astronomical diagrams divided into 28/29 Arabic-Latin Lunar Mansions (*Manzil*)**.
6. **The 77.5% Identifiability Wall Theorem (`23`)**: Out-of-sample (50/50 split) Quadratic Assignment decipherment recovers 1-to-1 word ciphers at $r = 1.000$ ($z = +18.96$), but proves that 6-row homophonic dispersion plus ~20% proclitic fusion erases **77.5%** of language-specific bigram PMI ($r = 0.2249, z = +5.47$ on true *Apicius* Latin vs. $r = 0.2242, z = +6.03$ on an Early German negative control). This explains mathematically why uncalibrated statistical attacks yield $z > +5$ "decipherments" in whichever language an investigator assumes.

![Phase V Summary: In-Situ Homophone Algebra, Label Decoupling & Nine-Rosettes Analysis](figures/fig11_isolog_algebra_and_labels.png)

![Phase V Summary: Pre-1501 Romance Clitics, 28 Lunar Mansions, QAP Wall & Steganography Audit](figures/fig12_vernacular_cosmos_stego.png)

---

## 14-Hypothesis Empirical Elimination & Survival Matrix

| # | Hypothesis / Proposed Mechanism | Key Empirical Evidence in This Repository | Verdict |
| :- | :--- | :--- | :--- |
| 1 | **Simple Monoalphabetic Cipher** | Validated MCMC 4-gram solver recovers **100%** of encrypted Latin control vs. **$5.5\%\text{–}15.4\%$** on Voynich; $h_2 = 2.12\text{ bits}$ violates monoalphabetic entropy invariance (`03`). | **Eliminated** |
| 2 | **Periodic Polyalphabetic (Alberti / Vigenère)** | Merged paleo-glyph $\text{IoC} = 0.0791$ (polyalphabetic flattens toward $\sim 0.042$); zero periodic lag peaks across $d = 1 \dots 50$ (`03`). | **Eliminated** |
| 3 | **Consonantal Abjad / Devoweled Latin** | Vowel-stripped Latin ($h_2 = 3.17\text{ bits}$) and Biblical Hebrew ($h_2 = 3.44\text{ bits}$) *increase* conditional entropy away from Voynich ($2.12\text{ bits}$) (`02`). | **Refuted** |
| 4 | **Word-Internal Anagramming (Alphagrams)** | Length-matched random gibberish achieves **$30.86\%$** Hebrew anagram lexicon hits (vs. Voynich $37.03\%$) due to combinatorial degrees of freedom (`03`). | **Falsified** |
| 5 | **Zodiac 1–30 Degree Numerals** | Across 833 same-degree label pairs in 8 Zodiac signs, positional match rate is **$0.00\%$** (cross-sign Jaccard $1.8\%$) (`05`). | **Eliminated** |
| 6 | **Bax (2014) Proper-Noun Phonetic Cribs** | Out-of-sample test across 76 unseen Herbal folios vs. 500 random phonetic tables: $\text{LCS} = 0.237$ vs. null $0.200$ ($z = +0.92, p = 0.188$) (`05`). | **Not Significant** |
| 7 | **Classical Chinese Monosyllabic / Radical-Syllable** | *Huangdi Neijing* 15k slice contains only 1,728 distinct Hanzi, capping vocabulary at $V = 352 \dots 1,516$ vs. Voynich $V = 4,029$ (`07`, `09`). | **Eliminated** |
| 8 | **322 Marginal Stars as Semantic Category Code** | **$90.75\%$** strict dotted/undotted visual alternation; statistically independent of recipe length ($p=0.13$), initials ($p=0.39$), and vocabulary ($p=0.42$) (`12`). | **Eliminated** |
| 9 | **Herbal Flower/Root Color Direct Captioning** | 400 Spearman tests across 54 Scribe-1 Herbal scans yield **0 significant hits** at Benjamini-Hochberg FDR $q < 0.05$ (FWER $p = 0.230$) (`15`). | **Eliminated** |
| 10 | **Same-Page Diagram Label (`@L`) Grounding in Prose** | Pharma ($p=0.59$), Balneo ($p=0.091$), and Cosmo ($p=0.131$) same-page label recurrence matches random other-page null; decoupled streams (`20`). | **Eliminated** |
| 11 | **Renaissance Acrostics & Cardano Skip-Grille ($k=1..12$)** | $79.1\%$ of 724 paragraph initials are `p/t/k` ($\text{IoC}=0.276$, LL gain $-0.060$); skip-decimation $k=1..12$ stays flat at $h_2 = 1.66\text{–}1.75\text{ bits}$ (`23`). | **Eliminated** |
| 12 | **Cardan Grille / Self-Citation Hoax (Rugg; Timm-Schinner)** | Fails homophone-folded 4-gram formula emergence ($z_4 = +1.91$ vs. Voynich $+5.54$), Zipf slope, and `<fRos>` syntactic `qo-` switching (`03`, `10`, `22`). | **Refuted** |
| 13 | **Single-Sheet 6-Row Tachygraphic Homophonic Cipher (`VMS-Ergo6`)** | Simultaneously matches $V=4,310$, $h_2=2.28$, recipe length $35.0$, positive `TopicMI`, Rank-6 SVD curve, and automatic label `qo-` vanishing (`17`, `22`). | **Primary Surviving Model** |
| 14 | **Pre-1501 N. Italian / Occitan-Catalan Medical-Astrological Substrate** | Pre-apostrophe clitic split-compound rate ($3.3\%\text{–}5.7\%$), Occitan-Catalan Zodiac glosses, and 28 Lunar Mansions (*Manzil*) converge geographically (`21`, `22`). | **Strongest Substrate Fit** |

---

## Repository Structure

```text
voynich-cryptanalysis/
├── index.html                        # Standalone Interactive Cryptanalysis Workbench (GitHub Pages)
├── docs/
│   └── REPORT.md                     # Full 5-Phase Empirical Research Monograph (with Figures 1-12)
├── scripts/
│   ├── ivtff_parser.py               # IVTFF 2.0 parser ($I section, $L Currier A/B, $H Scribe 1-5, . vs , spaces)
│   ├── 00_acquire_data.py            # Automated corpus, scan, and reference language fetcher
│   ├── 01_vision_paleography.py      # Spectral ink separation, baseline detection & gap forensics
│   ├── 02_info_theory_linguistics.py # H1, h2, Zipf, Fano factor, Lev-1 & devoweled Abjad tests
│   ├── 03_cryptanalysis_attacks.py   # Periodic IoC, validated MCMC 4-gram solver, anagram & hoax benchmarks
│   ├── 04_slot_grammar_scribes.py    # Unidirectional DAG slot automaton & 5-scribe TF-IDF PCA
│   ├── 05_crib_attacks.py            # Zodiac 300-nymph labels & Bax (2014) 500-trial Monte Carlo test
│   ├── 06_markov_naibbe_autokey.py   # Autokey-Naibbe+ state-linked cipher & boundary MI decomposition
│   ├── 07_east_asian_syllable_test.py# Classical Chinese medical syllable/tone benchmark (Huangdi Neijing)
│   ├── 08_syntax_paradigms_cognates.py # Split-compounds, paradigm density & Currier A<->B twin alignment
│   ├── 09_radical_syllable_and_fig07.py # Morpho-syllabic radical+tone ceiling test
│   ├── 10_homophone_clustering.py    # Distributional homophone folding & 4-supergram awakening
│   ├── 11_retokenize_nmf_tables.py   # Narrow-space clitic merging & Rank-6 Prefix x Suffix SVD
│   ├── 12_star_visual_and_herbal_ot.py # 322-star pilcrow alternation & Herbal A<->B QAP isomorphism
│   ├── 14_source_text_fingerprinting.py # 5 historical Latin medical/herbal source scale & spectrum tests
│   ├── 15_herbal_multimodal_vision.py# 54-folio botanical CV pigment extraction & Benjamini-Hochberg FDR
│   ├── 16_canonical_lexicon_and_isologs.py # 300 Canonical Lexemes, 180-folio leak scan & 157 Isologs
│   ├── 17_ergo6_unified_prototype.py # Prop-free single-sheet VMS-Ergo6 tachygraphic cipher prototype
│   ├── 19_isolog_alignment_automaton.py # Needleman-Wunsch alignment of 423 in-situ homophone swaps
│   ├── 20_same_page_label_grounding.py # Monte Carlo test of @L diagram labels vs. same-page @P prose
│   ├── 21_northern_italian_vernacular.py # Pre-1501 Venetian, Friulian, Occitan & Catalan clitic simulation
│   ├── 22_cosmological_rosettes_spatial.py # Nine-Rosettes <fRos> 3x3 grid & 28 Lunar Mansions audit
│   ├── 23_lexeme_qap_blind_decipherment.py # Held-out QAP identifiability wall, acrostic & Cardano skip audit
│   └── 25_render_english_figures.py  # Master renderer for publication-grade English Figures 1-12
├── outputs/                          # Verified JSON empirical metrics (01..23) & 300-Lexeme CSV dictionary
├── figures/                          # High-resolution English publication figures (fig01..fig12.png)
└── data/corpus/                      # ZL3b-n.txt, RF1b-er.txt, IA metadata & Greshko Naibbe reference tables
```

---

## Quick Reproduction

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Fetch external reference corpora and additional scans (cached automatically)
python scripts/00_acquire_data.py

# 3. Run any analysis module (01 through 23) or regenerate all 12 English figures
python scripts/16_canonical_lexicon_and_isologs.py
python scripts/17_ergo6_unified_prototype.py
python scripts/23_lexeme_qap_blind_decipherment.py
python scripts/25_render_english_figures.py
```

---

## Citation & License

Released under the [MIT License](LICENSE). Digital folio scans courtesy of the Beinecke Rare Book and Manuscript Library, Yale University (MS 408, Public Domain). IVTFF 2.0 reference transliterations (`ZL3b-n.txt`, `RF1b-er.txt`) by René Zandbergen and Gabriel Landini (*voynich.nu*). Official Naibbe reference implementation (`data/corpus/naibbe/`) by Michael A. Greshko (2025, MIT License).
