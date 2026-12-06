"""
ivtff_parser.py
Rigorous parser for IVTFF 2.0 (Zandbergen-Landini ZL3b-n.txt / RF1b-er.txt)
and fallback plain EVA transcriptions of the Voynich Manuscript (Beinecke MS 408).

Preserves:
- Folio-level metadata: Section ($I), Currier Language ($L), Scribe/Hand ($H), Quire ($Q)
- Locus type: Paragraph running text (P), Label (L), Circular/Radial ring (R/C), Title (T), Marginalia
- Space certainty: '.' (definite space) vs ',' (uncertain/narrow space)
- Clean EVA words (uncertain '*' glyphs filtered for strict statistical runs, tracked separately)
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Tuple


SECTION_NAMES = {
    "H": "Herbal (草藥篇)",
    "A": "Astronomical (天文篇)",
    "Z": "Zodiac (黃道星象篇)",
    "B": "Balneological/Biological (沐浴/生物篇)",
    "C": "Cosmological (宇宙圖譜篇)",
    "P": "Pharmaceutical (藥學容器篇)",
    "S": "Starred Recipes (星標配方篇)",
    "T": "Text-Only (純文本頁)",
}


@dataclass
class LocusRecord:
    folio: str
    locus_id: str
    locus_type: str  # 'P' paragraph, 'L' label, 'R'/'C' ring/circle, 'M' marginalia, 'X' other
    raw_text: str
    words_strict: List[str]          # split on both '.' and ',', clean EVA only
    words_certain_space: List[str]   # split ONLY on '.' (treats ',' as intra-word)
    uncertain_token_count: int = 0


@dataclass
class FolioRecord:
    folio: str
    quire: str = "?"
    section: str = "?"
    currier_lang: str = "?"
    hand: str = "?"
    extra_vars: Dict[str, str] = field(default_factory=dict)
    loci: List[LocusRecord] = field(default_factory=list)

    @property
    def paragraph_words(self) -> List[str]:
        out = []
        for loc in self.loci:
            if loc.locus_type == "P":
                out.extend(loc.words_strict)
        return out

    @property
    def all_words(self) -> List[str]:
        out = []
        for loc in self.loci:
            if loc.locus_type != "M":
                out.extend(loc.words_strict)
        return out

    @property
    def label_words(self) -> List[str]:
        out = []
        for loc in self.loci:
            if loc.locus_type in ("L", "R", "C"):
                out.extend(loc.words_strict)
        return out


def clean_ivtff_line_text(text: str) -> str:
    """Strip IVTFF comments, inline tags, and resolve [a:b] bracketed readings."""
    # Remove <! ... > comments and <...> inline tags like <->, <~>, <$...>
    text = re.sub(r"<![^>]*>", "", text)
    text = re.sub(r"<[^>]*>", ".", text)  # <-> drawing break acts as word separator
    # Resolve [a:b] or [a:b:c] alternatives to first reading 'a'
    def _pick_first(m):
        inner = m.group(1)
        return inner.split(":")[0]
    while "[" in text and "]" in text:
        new_text = re.sub(r"\[([^\[\]]+)\]", _pick_first, text)
        if new_text == text:
            break
        text = new_text
    # Unwrap {ch} ligature braces -> keep content inside braces, strip EVA plume/accent '''
    text = text.replace("{", "").replace("}", "").replace("'", "")
    # Replace rare @NNN; high-ASCII EVA glyph codes with 'x' placeholder so word isn't dropped, or strip
    text = re.sub(r"@[0-9]+;", "", text)
    # Remove line-end markers or certainty markers (!, ?, %, $) except '*' (illegible glyph)
    text = text.replace("!", "").replace("?", "")
    return text.strip()


VALID_EVA_RE = re.compile(r"^[a-zA-Z]+$")


def tokenize_ivtff_text(cleaned: str) -> Tuple[List[str], List[str], int]:
    """
    Returns (words_strict, words_certain_space, uncertain_count).
    words_strict splits on '.', ',', '-', '=', whitespace.
    words_certain_space splits on '.', '=', whitespace (joins ',' without space).
    """
    uncertain = 0
    raw_strict = re.split(r"[.,=\-\s]+", cleaned)
    words_strict = []
    for tok in raw_strict:
        if not tok:
            continue
        if "*" in tok or "&" in tok or ";" in tok or "@" in tok:
            uncertain += 1
            continue
        tok_low = tok.lower()
        if VALID_EVA_RE.match(tok_low):
            words_strict.append(tok_low)
        else:
            uncertain += 1

    # Certain-space only (merge ',' narrow gaps)
    merged_narrow = cleaned.replace(",", "")
    raw_cert = re.split(r"[.=\-\s]+", merged_narrow)
    words_cert = []
    for tok in raw_cert:
        if not tok:
            continue
        tok_low = tok.lower()
        if VALID_EVA_RE.match(tok_low):
            words_cert.append(tok_low)

    return words_strict, words_cert, uncertain


def classify_locus_type(locus_header: str) -> str:
    """
    In IVTFF 2.0, locus headers look like:
      <f1r.1,@P0>  or <f1r.P.1;H> or <f70v2.1,@Ro> or <f2r.1,@L0> or <f116v.1,@Lx>
    """
    # Check @code first
    m = re.search(r",[@+]([A-Za-z0-9]+)", locus_header)
    if m:
        code = m.group(1)
        if code.startswith("P"):
            return "P"
        if code.startswith("L"):
            # Note: @Lx or marginalia on f116v / f1r
            return "L"
        if code.startswith(("R", "C")):
            return "R"
        if code.startswith("T"):
            return "P"
        return "X"
    # Older IVTFF format <f1r.P.1>
    if ".P" in locus_header:
        return "P"
    if ".L" in locus_header or ".Z" in locus_header:
        return "L"
    if ".R" in locus_header or ".C" in locus_header:
        return "R"
    return "P"


def parse_ivtff_file(filepath: Path, transcriber_filter: Optional[str] = None) -> Dict[str, FolioRecord]:
    """
    Parses an IVTFF 2.0 file (like ZL3b-n.txt or RF1b-er.txt) or plain EVA file.
    If multiple transcribers exist per line (<f1r.1;H> vs <f1r.1;C>), selects `transcriber_filter`
    or defaults to the primary/first line if single-transcriber (like ZL3b-n.txt).
    """
    folios: Dict[str, FolioRecord] = {}
    text_content = filepath.read_text(encoding="utf-8", errors="replace")

    folio_header_re = re.compile(r"^<(f[0-9]+[rv][0-9]*)>\s*(?:<!([^>]*)>)?")
    locus_line_re = re.compile(r"^<(f[0-9]+[rv][0-9]*)\.([^>;]+)(?:;([A-Za-z]))?>\s*(.*)$")

    seen_loci = set()

    for raw_line in text_content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        # Check folio header
        fm = folio_header_re.match(line)
        if fm and "." not in line.split(">")[0]:
            f_id = fm.group(1)
            meta_str = fm.group(2) or ""
            rec = folios.setdefault(f_id, FolioRecord(folio=f_id))
            for vm in re.finditer(r"\$([A-Z])=([A-Za-z0-9]+)", meta_str):
                k, v = vm.group(1), vm.group(2)
                rec.extra_vars[k] = v
                if k == "I":
                    rec.section = v
                elif k == "Q":
                    rec.quire = v
                elif k == "L":
                    rec.currier_lang = v
                elif k == "H":
                    rec.hand = v
            continue

        # Check locus line
        lm = locus_line_re.match(line)
        if lm:
            f_id, loc_rest, trans_code, body = lm.groups()
            if transcriber_filter and trans_code and trans_code != transcriber_filter:
                continue
            loc_key = (f_id, loc_rest.split(",")[0])
            if trans_code and loc_key in seen_loci:
                continue
            seen_loci.add(loc_key)

            rec = folios.setdefault(f_id, FolioRecord(folio=f_id))
            full_header = f"<{f_id}.{loc_rest}>"
            ltype = classify_locus_type(full_header)
            # Detect explicitly non-Voynichese / extraneous marginalia (e.g., f116v michitonese or $X)
            if f_id == "f116v" and ("anchiton" in body.lower() or "michiton" in body.lower() or "poxleber" in body.lower() or "+" in body):
                ltype = "M"

            cleaned = clean_ivtff_line_text(body)
            w_strict, w_cert, unc = tokenize_ivtff_text(cleaned)
            rec.loci.append(LocusRecord(
                folio=f_id,
                locus_id=loc_rest,
                locus_type=ltype,
                raw_text=body,
                words_strict=w_strict,
                words_certain_space=w_cert,
                uncertain_token_count=unc,
            ))

    return folios


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent / "data" / "corpus"
    for candidate in ["ZL3b-n.txt", "RF1b-er.txt", "github_eva_voynich.txt"]:
        p = base / candidate
        if p.exists():
            fols = parse_ivtff_file(p)
            total_p_words = sum(len(f.paragraph_words) for f in fols.values())
            total_all_words = sum(len(f.all_words) for f in fols.values())
            print(f"[{candidate}] Folios={len(fols)}, AllWords={total_all_words:,}, ParagraphWords={total_p_words:,}")
