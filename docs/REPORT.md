# Empirical Cryptanalysis and Quantitative Linguistics of the Voynich Manuscript (Beinecke MS 408)

**A Five-Phase Computational Investigation Across 226 Folios, 38,230 Tokens, 56 Manuscript Scans, and 14 Historical Cryptographic & Linguistic Hypotheses — Strictly Without Fabricated Decipherments**

- **Live Interactive Workbench**: [https://agp1p7.github.io/voynich-cryptanalysis/](https://agp1p7.github.io/voynich-cryptanalysis/)
- **Primary Corpus**: Zandbergen-Landini IVTFF 2.0 Reference Transliteration (`ZL3b-n.txt`, May 2025; cross-checked against `RF1b-er.txt`) & Beinecke Rare Book and Manuscript Library MS 408 Digital Scans (`TheVoynichManuscript`, 1404–1438 CE 95% AMS $^{14}\text{C}$ CI).

---

## Executive Summary

Over more than a century of scholarship, announced "decipherments" of the Voynich Manuscript (Yale Beinecke MS 408) have repeatedly collapsed under out-of-sample testing due to excessive degrees of freedom (e.g., vowel invention, anagramming, cherry-picked botanical cribs, or lack of negative-control language baselines). This repository executes **24 reproducible computational experiments across five progressive phases**, pairing every cryptanalytic attack with **known-plaintext positive controls** and **Monte Carlo / Benjamini-Hochberg FDR negative controls**:

1. **Nine Major Hypotheses Mathematically or Empirically Refuted**: Simple monoalphabetic substitution, Alberti/Vigenère periodic polyalphabetic ciphers, consonantal abjads / devoweled Latin medical abbreviations, word-internal anagramming (Newbold / Kondrak-Hauer), Zodiac 1–30 degree numerals, Bax's (2014) phonetic proper-noun cribs, monosyllabic/morpho-syllabic Classical Chinese transcription, botanical color-to-word direct captioning, same-page diagram-label-to-prose grounding, and Renaissance acrostic / Cardano skip-grille cover steganography.
2. **Underlying Syntactic Structure Proven Genuine**: Distributional folding of 8,030 surface word types into **300 Canonical Lexemes (`VL-001`–`VL-300`)** awakens **77 repeated four-lexeme formulas** ($z_4 = +5.54, p < 10^{-7}$; matching genuine homophonic ciphertext $z_4 = +6.47$ and refuting Timm-Schinner self-citation $z_4 = +1.91$) and uncovers **157 cross-folio Homophonic Isolog line pairs** sharing up to **87.5% canonical lexeme sequences** despite near-zero surface word overlap.
3. **423 In-Situ Homophone Equations & Rank-6 Sub-Table Architecture**: Needleman-Wunsch alignment across 155 cross-folio isologs extracts **423 direct in-situ substitutions** ($46.6\%$ full suppletive homophones such as `qokal <-> qol` 13x and `lchedy <-> qokeey` 5x; $18.0\%$ prefix shifts; $15.1\%$ minim/loop allographs `qokedy <-> qokeedy` 14x; $11.8\%$ bench/gallows dual swaps `chedy <-> shedy` 24x). Clitic-merged `Prefix x Suffix` SVD reaches **$91.1\%\text{–}97.5\%$ cumulative $R^2$ at rank $k = 6$**, matching a 6-subtable homophonic system ($94.6\%$) rather than natural stem inflection ($70.0\%$ in Classical Latin).
4. **`VMS-Ergo6` Single-Sheet Tachygraphic Prototype & Single-Folio `<fRos>` Proof of the `qo-` Proclitic Law**: Resolving the 3.74x recipe-length blowup and zero topical clustering of Greshko's (2025) dice-and-cards Naibbe cipher, we construct **`VMS-Ergo6`** — a prop-free, single-sheet, 6-row wooden-ruler tachygraphic homophonic system that maps prepositions/conjunctions to `qo-` and bare nominal citations to `o-`. Within the single physical vellum foldout `<fRos>` (Nine Rosettes, Scribe 4), standalone labels drop to **`0.60%` `qo-`** (`61.90%` `o-`) while embedded short paragraphs on the exact same sheet rebound to **`11.76%` `qo-`**.
5. **Pre-1501 Romance Vernacular Clitic Orthography & 28 Lunar Mansions (`Manzil`)**: Because Pietro Bembo and Aldus Manutius introduced the vernacular apostrophe (`'`) in Venice only in **1501** (~70–90 years after the Voynich vellum), elided Northern Italian (Venetian, Friulian) and Occitan-Catalan proclitics (`l', d', s', qu'`, $3.36\%\text{–}6.65\%$ of tokens vs. $0.00\%$ in Classical Latin) written with hesitant narrow spaces naturally reproduce **$3.28\%\text{–}5.73\%$ split-compounds** (approaching Voynich's $6.28\%\text{–}6.43\%$ vs. Classical Latin's $0.51\%$), converging with the Occitan-Catalan Zodiac month glosses (`Abril, Iony, Iollet, Augst`) and **4 astronomical diagrams organized into 28/29 Arabic-Latin Lunar Mansions (*Mansiones Lunae*)**.
6. **The 77.5% Identifiability Wall Theorem**: Held-out (50/50 split) Quadratic Assignment (QAP) decipherment proves that while 1-to-1 word ciphers are recovered at $r = 1.000$ ($z = +18.96$), 6-row homophonic dispersion plus ~20% proclitic fusion erases **77.5%** of language-specific bigram PMI structure ($r = 0.2249, z = +5.47$ on true *Apicius* plaintext vs. $r = 0.2242, z = +6.03$ on an unrelated Early German negative control). Voynich Currier B aligns equally ($z \in [+4.23, +7.34]$) with Tuscan, Occitan, Middle English, Venetian, German, and Latin — proving mathematically why corpus-only statistical attacks cannot uniquely recover plaintext words without an external archival nomenclator sheet or bilingual parallel text.

---

## Phase I: Paleographic Computer Vision, Information Theory & Classical Cryptanalysis

### 1.1 Spectral Ink Separation & Intra-Line Space Forensics (`01_vision_paleography.py`)

Using high-resolution scans from Beinecke MS 408 (`f1r`, `f2r`, `f70v2`, `f78r`, and end-leaves), adaptive background normalization and chromatic separation isolate iron-gall text strokes from vermilion rubrication and copper-green bleed-through. Run-length measurement across `f1r` baselines reveals a **bimodal/trimodal horizontal gap distribution**: intra-word kerning (`1–5 px`), an ambiguous narrow-space transition band (`6–11 px`, corresponding to IVTFF uncertain comma spaces `,`, representing $12.8\%$ of inter-token boundaries), and definite word spaces (`>=12 px`, `.`). Standard Latin/German OCR (`ABBYY`) produces 100% false-positive gibberish on Voynich body folios while accurately reading the modern Yale bookplate.

![Figure 1: Opening Folio f1r Computer Vision Segmentation](../figures/fig01_f1r_vision_segmentation.png)

![Figure 2: Multi-Section Folio Gallery & Chromatic Pigment Quantification](../figures/fig02_folio_gallery_ink_analysis.png)

### 1.2 Information-Theoretic & Quantitative Linguistic Benchmarks (`02_info_theory_linguistics.py`)

Evaluated on length-matched 15,000-word streams against nine historical Indo-European, Uralic, Semitic, and Sinitic corpora:
- **Unigram vs. Conditional Entropy Anomaly**: Voynich exhibits normal unigram character entropy ($H_1 = 3.86\text{ bits}$) and a textbook Zipf power-law slope ($\alpha = 0.925, R^2 = 0.991$), yet its conditional character entropy plunges to **$h_2 = 2.12\text{ bits/char}$** ($1.99\text{ bits}$ in Currier B), far below European alphabetic languages ($3.12\text{–}3.36\text{ bits}$).
- **Refutation of Consonantal Abjad & Vowel-Drop Hypotheses**: Stripping vowels from Classical Latin *increases* conditional unpredictability to **$h_2 = 3.17\text{ bits}$**, and consonantal Biblical Hebrew reaches **$h_2 = 3.44\text{ bits}$** — moving in the exact opposite direction from Voynichese.
- **Word-Length Binomial Narrowing & Adjacent Near-Rhymes**: Voynich word lengths concentrate tightly in 4–6 characters ($\text{Fano} = 0.65$), while adjacent Levenshtein-1 near-rhymes ($2.96\%, z = +21.4$ over word-shuffled null) and exact adjacent word repeats ($0.96\%$) exceed European prose by an order of magnitude.

![Figure 3: Information-Theoretic & Linguistic Benchmarks](../figures/fig03_info_theory_linguistics.png)

### 1.3 Classical Cipher Attacks & Generative Model Benchmarks (`03_cryptanalysis_attacks.py`)

- **Polyalphabetic Scan**: Merged paleo-glyph Index of Coincidence ($\text{IoC} = 0.0791$) shows zero periodic spikes across lags $d = 1 \dots 50$, ruling out Alberti/Vigenère periodic polyalphabetic encryption.
- **Validated MCMC Simulated-Annealing 4-Gram Solver**: Recovers **100%** of monoalphabetically encrypted Virgil Latin, but achieves only **$5.5\%\text{–}15.4\%$** lexicon hits on Voynichese across Latin, Italian, German, and Consonantal Hebrew language models.
- **Refutation of Anagram Decipherments**: Allowing letter permutation inside tokens (alphagrams) yields a $37.03\%$ Hebrew dictionary match rate on Voynich — alongside **$30.86\%$ on length-matched random gibberish**, proving that anagram-based readings are combinatorial artifacts of high lexicon density.

![Figure 4: Classical Cryptanalytic Attacks & Competing Models](../figures/fig04_cryptanalysis_attacks.png)

### 1.4 Intra-Word Slot Automaton, Currier A/B & the Five Scribes (`04_slot_grammar_scribes.py`)

- **Unidirectional DAG Slot Grammar**: Under an optimal topological glyph ordering (`q -> f/p -> s -> ch -> k/t -> e -> a/o -> i/n -> r/l/m -> y`), **$83.1\%\text{–}86.8\%$** of all intra-word character transitions move strictly left-to-right (vs. $62.4\%$ in Latin).
- **Unsupervised Recovery of Currier A/B & Davis's 5 Scribes**: Character $n$-gram TF-IDF PCA separates Currier Language A and B with **$99.48\%$ unsupervised accuracy** ($\text{ARI} = 0.979$), aligning cleanly with Lisa Fagin Davis's (2020) five paleographic hands (`-edy` rises from **$0.15\%$** in Scribe 1 to **$20.17\%$** in Scribe 2).

![Figure 5: Intra-Word Slot Automaton & Five Scribes PCA](../figures/fig05_slot_grammar_scribes.png)

### 1.5 Contextual Cribs & Out-of-Sample Monte Carlo Audit (`05_crib_attacks.py`)

- **Zodiac 1–30 Numerals**: Across 833 same-degree label pairs in 8 complete Zodiac signs, positional match rate is **$0.00\%$** (cross-sign Jaccard $1.8\%$).
- **Bax (2014) Phonetic Cribs**: Evaluated out-of-sample across 76 unseen Herbal folios against 500 random phonetic tables, Bax's consonant-skeleton similarity ($\text{LCS} = 0.237$ vs. null $0.200 \pm 0.040$) yields **$z = +0.92, p = 0.188$** (statistically indistinguishable from chance).

![Figure 6: Contextual Crib Attacks & Bax Monte Carlo Validation](../figures/fig06_crib_attacks.png)

---

## Phase II & III: Morpho-Syllabic Ceilings, Homophone Folding & Rank-6 Factorization

### 2.1 Classical Chinese Syllable/Radical Ceiling & Currier A/B Cognates (`06`–`09`)

Testing the East Asian monosyllabic/morpho-syllabic hypothesis on *Huangdi Neijing Suwen* (643,000 characters; 15,000-syllable benchmark slice) demonstrates that while toned syllables match Voynich's high DAG rigidity ($86.8\%$), 15,000 characters of Classical Chinese medical prose contain only **1,728 distinct Hanzi**, capping toneless/toned/radical+syllable vocabularies at **$V = 352 \dots 1,516$** — far below Voynich's **$V = 4,029$** word types per 15,000 tokens. Meanwhile, unsupervised distributional role vectors align Currier A and B functional twins without glyph overlap (`chol <-> qokedy` role cosine **$0.976$**).

![Figure 7: Phase II Frontier Tests](../figures/fig07_phase2_frontier_tests.png)

### 2.2 Homophone Equivalence Folding, Rank-6 Tables & 322 Marginal Stars (`10`–`13`)

- **Awakening Hidden Multi-Word Formulas**: Collapsing Currier B words into $K = 200$ distributional equivalence classes recovers **77 repeated 4-supergrams** ($z_4 = +5.54, p < 10^{-7}$ over frequency-matched random partitions), matching genuine Naibbe ciphertext ($z_4 = +6.47$) and refuting Timm-Schinner self-citation ($z_4 = +1.91$).
- **Rank-6 Prefix $\times$ Suffix Factorization**: Merging $8.9\%$ narrow-space clitics and factoring the $40 \times 40$ `Prefix x Suffix` matrix yields **$91.09\%$ (Currier B) to $97.47\%$ (Currier A) cumulative variance at rank $k = 6$**, matching a 6-table homophonic cipher ($94.57\%$).
- **322 Starred-Recipe Marginal Stars**: On mixed folios, **$90.75\%$** of adjacent stars alternate strictly between dotted and undotted forms while remaining statistically independent of recipe length ($p = 0.129$), initial gallows ($p = 0.390$), and vocabulary ($p = 0.420$) — proving they function as medieval alternating red/blue paragraph pilcrows (`¶`), not semantic category codes.

![Figure 8: Phase III Deep Structural Attacks](../figures/fig08_phase3_deep_attacks.png)

---

## Phase IV: Source Text Fingerprinting, Botanical CV Audit, 300-Lexeme Dictionary & `VMS-Ergo6`

### 3.1 Medieval Source Scale & 54-Folio Botanical Computer Vision Audit (`14`–`15`)

- **Source Scale Fingerprinting**: Vanilla letter-pair Naibbe inflates short *Apicius* Latin recipes ($27.5$ words) by **$3.74\times$** to **$102.8$ tokens** (incompatible with Voynich Starred Recipes at $39.9$ tokens), whereas a $1.2\text{–}1.4\times$ word/tachygraphic scale fits *Apicius* and hexameter herbal *Macer Floridus* closely.
- **Multiple-Testing FDR Audit on 54 Scribe-1 Herbal Scans**: Measuring blue flower pigment, red flower/stem pigment, root mass, and green foliage across 54 Herbal A scans against 100 lexical clusters (400 Spearman tests) yields 26 raw $p < 0.05$ hits (vs. $20.0$ expected by chance), collapsing to **0 significant hits after Benjamini-Hochberg FDR correction** ($\min q = 0.232$; 500-shuffle FWER $p = 0.230$).

![Figure 9: Historical Source Fingerprinting & Botanical CV FDR Audit](../figures/fig09_source_and_multimodal.png)

### 3.2 Canonical 300-Lexeme Dictionary, Zero-Leak Scan & `VMS-Ergo6` Prototype (`16`–`18`)

- **Zero Unencrypted Leaks Across 180 Folios**: Every folio ($\ge 30$ tokens) falls strictly within **$h_2 \in [1.512, 2.231]\text{ bits}$** (max folio `f67r2` = $2.231\text{ bits}$), confirming zero unencrypted plaintext leaks anywhere in the codex.
- **157 Cross-Folio Homophonic Isologs**: Scanning 1.06 million cross-folio line pairs under `VL-001..300` uncovers **157 parallel re-enciphered lines** (e.g., Balneological `f76v.11` Scribe 2 $\leftrightarrow$ Starred Recipe `f108v.35` Scribe 3: **87.5% lexeme overlap** vs. 20% surface overlap).
- **`VMS-Ergo6` Single-Sheet Ruler Prototype**: Encodes one plaintext word as one tachygraphic sign-group using a 6-row sliding wooden ruler, mapping proclitic function words (`et, in, ad, de, cum, non`) to `qo-`. Simultaneously achieves $V = 4,310$, $H_1 = 3.75\text{ bits}$, $h_2 = 2.28\text{ bits}$, mean *Apicius* recipe length **$35.0$ words**, $20\times$ higher `TopicMI` ($+0.064\text{ bits}$), and automatic drop of `qo-` from **$12.54\%$** in prose to **$0.00\%$** on standalone labels.

![Figure 10: 300-Lexeme Dictionary, Zero-Leak Proof, VMS-Ergo6 & 157 Isologs](../figures/fig10_lexicon_ergo6_isologs.png)

---

## Phase V: In-Situ Homophone Algebra, Label Decoupling, Pre-1501 Romance Clitics, Nine-Rosettes Cosmology & the Identifiability Theorem

### 4.1 In-Situ Homophone Algebra, Label Decoupling & Nine-Rosettes (`<fRos>`) Switch (`19`, `20`, `22`)

- **423 Attested In-Situ Substitutions**: Alignment of 155 cross-folio isologs partitions Voynich homophonic variation into $46.6\%$ full suppletive sub-table swaps (`qokal <-> qol` 13x, `lchedy <-> qokeey` 5x), $18.0\%$ prefix shifts, $15.1\%$ minim/loop free variants (`qokedy <-> qokeedy` 14x, `qokaiin <-> qokain` 14x), $11.8\%$ bench/gallows swaps (`chedy <-> shedy` 24x), and $8.5\%$ suffix shifts.
- **Decoupling of Diagram Labels (`@L`) and Running Prose (`@P`)**: Across Pharmaceutical (244 labels, $p = 0.59$), Balneological (82 labels, $p = 0.091$), and Cosmological (489 labels, $p = 0.131$) dual folios, same-page labels do not recur in same-page paragraphs above random same-section folios even after `o- <-> qo-` inflection and `VL-300` folding — proving labels and prose were copied as decoupled streams.
- **Single-Sheet `<fRos>` Proclitic Proof & 28 Lunar Mansions**: Within `<fRos>` (539 tokens, Scribe 4), 168 standalone map labels carry **`0.60%` `qo-`** (`61.90%` `o-`) whereas embedded short prose blocks on the same vellum sheet rebound to **`11.76%` `qo-`** (`15.30%–17.96%` on reverse prose panels `f86v3`/`f86v6`). Across 29 radial astronomical diagrams, alongside 12 Western $30^\circ$/$15^\circ$ Zodiac diagrams and Wind Roses (`f67r2` = 32 sectors), **4 diagrams (`f67v1`, `f68r1`, etc.) display 28/29 radial sectors** matching the medieval Arabic-Latin **28 Lunar Mansions (*Manzil* / *Mansiones Lunae*)**.

![Figure 11: In-Situ Homophone Algebra, Label Decoupling & Nine-Rosettes Analysis](../figures/fig11_isolog_algebra_and_labels.png)

### 4.2 Pre-1501 Romance Vernacular Clitics, Steganography Refutation & the QAP Identifiability Theorem (`21`, `23`)

- **Pre-1501 Apostrophe Chronology**: Before Pietro Bembo and Aldus Manutius introduced the apostrophe (`'`) in Venice in **1501**, scribes copying Northern Italian (Venetian $3.36\%$, Friulian $4.58\%$) or Occitan-Catalan ($6.65\%$, $6.56\%$) elided proclitics (`l', d', s', qu'`) oscillated between fusion and narrow spacing, generating **$3.28\%\text{–}5.73\%$ split-compounds** ($6\text{–}11\times$ Classical Latin's $0.51\%$, matching Voynich's $6.43\%$).
- **Refutation of Renaissance Acrostic & Cardano Skip-Grille Steganography**: Across 724 paragraph initials (`<%>`), three ornamental gallows (`p, t, k`) monopolize **$79.1\%$** of positions ($\text{IoC} = 0.276$, Latin bigram log-likelihood gain $-0.060$ vs. shuffled). Decimating every $k$-th word ($k = 1 \dots 12$) leaves conditional entropy locked flat inside **$[1.663, 1.751]\text{ bits}$**, ruling out null-word grille steganography.
- **The 77.5% Identifiability Wall**: On held-out test halves, Frank-Wolfe QAP recovers 1-to-1 enciphered *Apicius* perfectly ($r = 1.000, z = +18.96$), but on `VMS-Ergo6` homophonic ciphertext, held-out correlation drops **77.5%** to $r = 0.2249$ ($z = +5.47$) — indistinguishable from an unrelated Early German negative control ($r = 0.2242, z = +6.03$) and matching Voynich's uniform alignment band ($z \in [+4.23, +7.34]$) across all tested European languages.

![Figure 12: Pre-1501 Romance Clitics, 28 Lunar Mansions, QAP Wall & Steganography Audit](../figures/fig12_vernacular_cosmos_stego.png)

---

## Actionable Frontiers for True Decipherment

Because internal statistical frequency attacks hit a provable $77.5\%$ homophonic non-identifiability ceiling, genuine plaintext recovery requires **external historical-archival or physical-forensic anchors**:
1. **Cross-Section Formula Crib Matching in 15th-Century Northern Italian Balneological Manuals (*De balneis*)**: Matching the 10-word parallel formula shared between Balneological `f76v.11` and Starred Recipe `f108v.35` against recurring closing prescriptions in 1400–1450 Paduan/Venetian/Montpellier vernacular thermal-bath treatises (e.g., Michele Savonarola, Pietro d'Abano).
2. **Archival Search for a Single-Sheet 6-Row Tachygraphic Nomenclator**: Screening uncatalogued 15th-century Northern Italian cipher sheets (Milanese Sforza / Tranchedino diplomatic archives, Venetian Council of Ten, Paduan medical collections) using our reconstructed physical template (`6` horizontal onset rows, standalone `qo-` proclitic column, `o-` nominal citation prefix).
3. **High-Resolution XRF / Multispectral Ink Comparison**: Comparing iron-gall trace-element ratios between the main Voynichese text and the Occitan-Catalan Zodiac month glosses (`Abril, Iony, Iollet, Augst`) as well as `f116v` marginalia.

---

## References

1. **Bowern, C., & Lindemann, L.** (2021). The Linguistics of the Voynich Manuscript. *Annual Review of Linguistics*, 7, 285–308.
2. **Davis, L. F.** (2020). How Many Glyphs and How Many Scribes? Digital Paleography and the Voynich Manuscript. *Manuscript Studies*, 5(1), 164–180.
3. **Greshko, M. A.** (2025). The Naibbe cipher: a substitution cipher that encrypts Latin and Italian as Voynich Manuscript-like ciphertext. *Cryptologia*. https://doi.org/10.1080/01611194.2025.2566408
4. **Hodgins, G., et al.** (2009/2011). University of Arizona AMS Radiocarbon Dating of Beinecke MS 408 Vellum (1404–1438 CE, 95% CI) & McCrone Associates Pigment Analysis Report, Yale Beinecke Library.
5. **Kondrak, G., & Hauer, B.** (2016). Decoding Anagrammed Texts Written in an Unknown Language and Script. *Transactions of the Association for Computational Linguistics*, 4, 75–86.
6. **Montemurro, M. A., & Zanette, D. H.** (2013). Keywords and Co-Occurrence Patterns in the Voynich Manuscript: An Information-Theoretic Analysis. *PLOS ONE*, 8(6), e66344.
7. **Rugg, G.** (2004). An Elegant Hoax? A Possible Solution to the Voynich Manuscript. *Cryptologia*, 28(1), 31–46.
8. **Timm, T., & Schinner, A.** (2020). A possible generating algorithm of the Voynich manuscript. *Cryptologia*, 44(1), 1–19.
9. **Zandbergen, R., & Landini, G.** (2025). Interlinear Voynich Transcription File Format (IVTFF 2.0) & `ZL3b-n` Reference Corpus, *voynich.nu*.
