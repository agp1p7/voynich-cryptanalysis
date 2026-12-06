import requests
from pathlib import Path

ref = Path(__file__).resolve().parent.parent / "data" / "reference_langs"

for lang, out_name in [("la", "latin_vulgate_herbal.txt"), ("hu", "hungarian_classic.txt")]:
    r = requests.get(f"https://gutendex.com/books?languages={lang}", timeout=25).json()
    for b in r.get("results", [])[:10]:
        # Ensure single-language book
        if b.get("languages") != [lang]:
            continue
        fmts = b.get("formats", {})
        txt_url = fmts.get("text/plain; charset=utf-8") or fmts.get("text/plain; charset=us-ascii") or fmts.get("text/plain")
        if txt_url:
            tr = requests.get(txt_url, timeout=30)
            if tr.status_code == 200 and len(tr.text) > 150000:
                (ref / out_name).write_text(tr.text, encoding="utf-8")
                print(f"Downloaded {lang} -> {b.get('title')} ({len(tr.text):,} chars)")
                print("Sample:", tr.text[6000:6300].replace("\n", " "))
                break
