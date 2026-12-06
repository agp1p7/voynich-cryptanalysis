"""
20_same_page_label_grounding.py
Phase V - Attack 2:
Same-Page Diagram Label (@L) <-> Running Prose (@P) Cross-Reference Grounding Test
on Pharmaceutical (f88r..f102v) and Balneological/Biological (f75r..f84v) Folios!

Tests whether standalone labels written next to plant roots/jars (Pharmaceutical) or bathing
figures/tubes (Balneological) reappear in the compounding/explanatory paragraphs WRITTEN ON THE
VERY SAME PAGE significantly more often than in paragraphs of OTHER pages in the SAME section!

Evaluates 4 morphological matching levels (each with a 1,000-trial Within-Section Permutation p-value):
Level 1: Exact Surface Word Match (w_label in Prose(same_folio))
Level 2: Nominal 'o-' Stripped / 'qo-' Swapped Inflectional Match!
         (Directly testing our Phase-IV discovery that standalone labels carry nominal 'o-'/'ok-'/'ot-'
          while prose stems drop 'o-' or take proclitic 'qo-': e.g., label 'okedy' <-> prose 'qokedy' / 'kedy'!)
Level 3: Core 4-Character Root Stem Match
Level 4: Canonical Homophone Lexeme Match (VL-001..300)
"""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Set

import numpy as np

from ivtff_parser import parse_ivtff_file
from importlib import util as import_util

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
OUT_DIR = BASE_DIR / "outputs"

spec16 = import_util.spec_from_file_location("lex16", BASE_DIR / "scripts" / "16_canonical_lexicon_and_isologs.py")
lex16 = import_util.module_from_spec(spec16)
spec16.loader.exec_module(lex16)


def generate_inflected_prose_forms(label_word: str) -> Set[str]:
    """Generates predicted prose inflections of a nominal @L label under the o- <-> qo-/∅ rule."""
    forms = {label_word}
    if label_word.startswith("o") and len(label_word) >= 4:
        bare = label_word[1:]
        forms.add(bare)
        forms.add("qo" + bare)
        forms.add("q" + label_word)  # e.g., okedy -> qokedy, otaiin -> qotaiin!
        forms.add("l" + bare)
        forms.add("d" + bare)
    if label_word.endswith("y") and len(label_word) >= 4:
        forms.add(label_word[:-1] + "aiin")
        forms.add(label_word[:-1] + "edy")
    return forms


def core_root(w: str) -> str:
    s = re.sub(r"^(qo|ok|ot|op|of|ol|or|ch|sh|o|y|d|s)", "", w)
    s = re.sub(r"(aiin|oiin|iin|eedy|edy|ody|dy|ey|am|an|ar|al|or|ol|y|m|s)$", "", s)
    return s if len(s) >= 2 else w[:3]


def evaluate_section_same_page_grounding(section_code: str, section_name: str, folios: Dict, w2lex: Dict[str, str], n_perm: int = 1000) -> Dict:
    # Collect folios in this section that have BOTH >= 2 labels (@L) AND >= 20 prose words (@P)!
    sec_folios = []
    for f in folios.values():
        if f.section == section_code:
            lbls = [w for w in f.label_words if len(w) >= 3]
            prose = [w for w in f.paragraph_words if len(w) >= 3]
            if len(lbls) >= 2 and len(prose) >= 20:
                sec_folios.append({
                    "folio": f.folio,
                    "hand": f.hand,
                    "lang": f.currier_lang,
                    "labels": lbls,
                    "prose_set": set(prose),
                    "prose_roots": {core_root(w) for w in prose},
                    "prose_lex": {w2lex.get(w, w) for w in prose},
                })

    if len(sec_folios) < 4:
        return {"section": section_name, "eligible_folios": len(sec_folios), "note": "Too few dual-locus folios"}

    def calc_four_rates(label_folio_list, prose_folio_list):
        tot_lbl = 0
        h_exact = h_infl = h_root = h_lex = 0
        matched_examples = []
        for lf, pf in zip(label_folio_list, prose_folio_list):
            pset = pf["prose_set"]
            proots = pf["prose_roots"]
            plex = pf["prose_lex"]
            for lw in lf["labels"]:
                tot_lbl += 1
                if lw in pset:
                    h_exact += 1
                    matched_examples.append(f"[{lf['folio']}] Exact: {lw}")
                infl_cands = generate_inflected_prose_forms(lw)
                inter_infl = infl_cands & pset
                if inter_infl:
                    h_infl += 1
                    if lw not in pset:
                        matched_examples.append(f"[{lf['folio']}] Inflected: {lw} -> {sorted(inter_infl)[0]}")
                if core_root(lw) in proots:
                    h_root += 1
                if w2lex.get(lw, lw) in plex:
                    h_lex += 1
        return (
            h_exact / max(1, tot_lbl) * 100,
            h_infl / max(1, tot_lbl) * 100,
            h_root / max(1, tot_lbl) * 100,
            h_lex / max(1, tot_lbl) * 100,
            tot_lbl,
            matched_examples,
        )

    obs_ex, obs_in, obs_rt, obs_lx, tot_lbls, examples = calc_four_rates(sec_folios, sec_folios)

    rng = random.Random(2026)
    null_ex, null_in, null_rt, null_lx = [], [], [], []
    shuffled_prose = list(sec_folios)
    for _ in range(n_perm):
        rng.shuffle(shuffled_prose)
        ne, ni, nr, nl, _, _ = calc_four_rates(sec_folios, shuffled_prose)
        null_ex.append(ne)
        null_in.append(ni)
        null_rt.append(nr)
        null_lx.append(nl)

    def stat_pack(obs, nulls):
        arr = np.array(nulls)
        mu, sd = float(arr.mean()), float(arr.std()) + 1e-9
        pval = float(np.mean(arr >= obs))
        z = float((obs - mu) / sd)
        return {
            "same_page_hit_pct": round(obs, 2),
            "other_page_null_mean_pct": round(mu, 2),
            "z_score": round(z, 2),
            "perm_p_value": round(pval, 4),
        }

    return {
        "section": section_name,
        "eligible_dual_folios": len(sec_folios),
        "total_labels_tested": tot_lbls,
        "level1_exact_surface_match": stat_pack(obs_ex, null_ex),
        "level2_o_to_qo_inflected_match": stat_pack(obs_in, null_in),
        "level3_stripped_root_match": stat_pack(obs_rt, null_rt),
        "level4_canonical_lexeme_match": stat_pack(obs_lx, null_lx),
        "sample_same_page_matches": examples[:15],
    }


def main():
    print("Running 20_same_page_label_grounding.py ...")
    folios = parse_ivtff_file(CORPUS_DIR / "ZL3b-n.txt")
    _, w2lex = lex16.build_canonical_lexicon(folios, n_lexemes=300)

    res_P = evaluate_section_same_page_grounding("P", "Pharmaceutical (藥學容器與根葉標籤篇 f88r-f102v)", folios, w2lex)
    res_B = evaluate_section_same_page_grounding("B", "Balneological (沐浴水池與女性人物標籤篇 f75r-f84v)", folios, w2lex)
    res_C = evaluate_section_same_page_grounding("C", "Cosmological (宇宙圓環與方位圖譜篇)", folios, w2lex)

    for r in [res_P, res_B, res_C]:
        print(f"\n=== {r['section']} (Folios={r.get('eligible_dual_folios')}, Labels={r.get('total_labels_tested')}) ===")
        if "level1_exact_surface_match" not in r:
            print(" ", r.get("note"))
            continue
        for k in ["level1_exact_surface_match", "level2_o_to_qo_inflected_match", "level3_stripped_root_match", "level4_canonical_lexeme_match"]:
            d = r[k]
            print(f"  {k:<32}: SamePage={d['same_page_hit_pct']:>6.2f}% vs Null={d['other_page_null_mean_pct']:>6.2f}% | z={d['z_score']:>+5.2f}, p={d['perm_p_value']:.4f}")
        print("  Sample Matches:", r["sample_same_page_matches"][:6])

    out_json = {"pharmaceutical": res_P, "balneological": res_B, "cosmological": res_C}
    (OUT_DIR / "20_same_page_label_grounding.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved 20_same_page_label_grounding.json")


if __name__ == "__main__":
    main()
