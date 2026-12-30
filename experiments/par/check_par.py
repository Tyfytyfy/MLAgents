"""Kontrola rękopisu (repozytorium ml-agents-par, domyślnie ../ml-agents-par) wobec wymagań PAR (https://www.par.pl/Dla-autorow/Wazne-informacje).

Sprawdza:
  - tytuł PL i EN do 80 znaków;
  - streszczenie PL i EN: 150–200 słów, najwyżej 1500 znaków ze spacjami;
  - słowa kluczowe PL i EN: 5–8, tyle samo w obu językach;
  - objętość: 0,6–1 arkusza wydawniczego (24 000–40 000 znaków ze spacjami; szacunek bez rysunków i wzorów);
  - rysunki: każdy rys. ma osobny plik PNG/JPG/TIFF/EPS z numerem w nazwie, min. 300 dpi i 1000 px szerokości;
  - podpisy rysunków i tytuły tabel w dwóch językach (\\podpisrys, \\podpistab zamiast \\caption);
  - bibliografia: cytowane klucze istnieją, wpisy bez DOI (ostrzeżenie);
  - wersja do recenzji: \\recenzjatrue włączone;
  - pozostałe znaczniki \\dopisz{...}.

Uruchomienie z katalogu repozytorium:  python3 -m experiments.par.check_par [--final]
Kod wyjścia 1, gdy jest błąd. Ostrzeżenia i \\dopisz są błędami tylko z --final (przed wysłaniem).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = Path(os.environ.get("PAR_PAPER_DIR", ROOT.parent / "ml-agents-par"))  # repozytorium rękopisu

errors: list[str] = []
warnings: list[str] = []


def strip_comments(tex: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", tex)


def plain(tex: str) -> str:
    """Przybliżony tekst widoczny w PDF: bez komentarzy, poleceń i nawiasów."""
    t = strip_comments(tex)
    for a, b in (("{,}", ","), ("\\textminus", "−"), ("\\,", ""), ("\\%", "%"), ("~", " ")):
        t = t.replace(a, b)
    t = re.sub(r"\\(cite|ref|label|input|includegraphics|addbibresource|eqref)\*?(\[[^\]]*\])?\{[^}]*\}", "", t)
    t = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?(\{[^}]*\})?", "", t)
    t = re.sub(r"\\[a-zA-Z@]+\*?", " ", t)
    t = re.sub(r"[{}$~\\]", " ", t)
    t = t.replace("--", "–")
    return re.sub(r"\s+", " ", t).strip()


def read(rel: str) -> str:
    return (P / rel).read_text(encoding="utf-8")


def has_todo(tex: str) -> bool:
    return "\\dopisz" in strip_comments(tex)


def check_titles() -> None:
    for lang in ("pl", "en"):
        t = plain(read(f"metadane/tytul_{lang}.tex"))
        status = f"tytuł {lang.upper()}: {len(t)} znaków (limit 80)"
        (errors if len(t) > 80 else []).append(status)
        print(("BŁĄD  " if len(t) > 80 else "ok    ") + status)


def check_abstracts(final: bool) -> None:
    for lang in ("pl", "en"):
        raw = read(f"metadane/streszczenie_{lang}.tex")
        if has_todo(raw):
            msg = f"streszczenie {lang.upper()}: jeszcze nienapisane (\\dopisz)"
            (errors if final else warnings).append(msg)
            print("uwaga " + msg)
            continue
        t = plain(raw)
        words, chars = sum(1 for w in t.split() if re.search(r"\w", w)), len(t)  # znaki jak „<” nie są słowami
        bad = not (150 <= words <= 200) or chars > 1500
        msg = f"streszczenie {lang.upper()}: {words} słów (150–200), {chars} znaków ze spacjami (do 1500)"
        if bad:
            errors.append(msg)
        print(("BŁĄD  " if bad else "ok    ") + msg)


def check_keywords() -> None:
    counts = {}
    for lang in ("pl", "en"):
        kw = [k.strip() for k in plain(read(f"metadane/slowa_kluczowe_{lang}.tex")).split(",") if k.strip()]
        counts[lang] = len(kw)
        bad = not (5 <= len(kw) <= 8)
        msg = f"słowa kluczowe {lang.upper()}: {len(kw)} (5–8)"
        if bad:
            errors.append(msg)
        print(("BŁĄD  " if bad else "ok    ") + msg)
    if counts["pl"] != counts["en"]:
        msg = f"słowa kluczowe: różna liczba PL ({counts['pl']}) i EN ({counts['en']})"
        warnings.append(msg)
        print("uwaga " + msg)


def body_files() -> list[Path]:
    return sorted((P / "sekcje").glob("*.tex"))


def check_length() -> None:
    parts = [read(f"metadane/{f}") for f in (
        "tytul_pl.tex", "tytul_en.tex", "streszczenie_pl.tex", "streszczenie_en.tex",
        "slowa_kluczowe_pl.tex", "slowa_kluczowe_en.tex")]
    parts += [f.read_text(encoding="utf-8") for f in body_files()]
    parts += [p.read_text(encoding="utf-8") for p in (P / "generated").glob("tab_*.tex")]
    n = sum(len(plain(x)) for x in parts)
    msg = (f"objętość: ok. {n} znaków ze spacjami bez bibliografii (min. 24 000, maks. 40 000; "
           f"rysunki i wzory liczą się osobno: 3000 cm² = 1 arkusz)")
    if n > 40000:
        errors.append(msg)
        print("BŁĄD  " + msg)
    elif n < 24000:
        warnings.append(msg)
        print("uwaga " + msg)
    else:
        print("ok    " + msg)


def png_info(path: Path):
    try:
        from PIL import Image
    except ImportError:
        return None
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (None, None))[0]
        return im.size[0], dpi


def check_figures() -> None:
    tex = "\n".join(strip_comments(f.read_text(encoding="utf-8")) for f in body_files())
    figs = re.findall(r"\\begin\{figure\}(.*?)\\end\{figure\}", tex, flags=re.S)
    for i, fig in enumerate(figs, start=1):
        m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{rysunki/([^}]+)\}", fig) or \
            re.search(r"\\input\{rysunki/([^}]+)\}", fig)
        stem = Path(m.group(1)).stem if m else "?"
        if not stem.startswith(f"rys{i}_"):
            errors.append(f"rys. {i}: plik {stem} nie ma numeru rys{i}_ w nazwie (PAR: nazwy zgodne z numeracją)")
            print(f"BŁĄD  rys. {i}: nazwa pliku {stem} niezgodna z numeracją")
        raster = [p for ext in ("png", "jpg", "jpeg", "tif", "tiff", "eps") for p in (P / "rysunki").glob(f"{stem}.{ext}")]
        if not raster:
            msg = f"rys. {i} ({stem}): brak osobnego pliku PNG/JPG/TIFF/EPS do wysłania redakcji"
            warnings.append(msg)
            print("uwaga " + msg)
        for r in raster:
            if r.suffix.lower() != ".png":
                print(f"ok    rys. {i}: {r.name} (format {r.suffix}, rozdzielczości nie sprawdzam)")
                continue
            info = png_info(r)
            if info is None:
                print(f"uwaga rys. {i}: brak Pillow, nie sprawdzam {r.name}")
                continue
            w, dpi = info
            bad = w < 1000 or (dpi is not None and dpi < 299.5)
            msg = f"rys. {i}: {r.name} {w} px szerokości, {dpi and round(dpi)} dpi (min. 1000 px, 300 dpi)"
            if bad:
                errors.append(msg)
            print(("BŁĄD  " if bad else "ok    ") + msg)
        if "\\podpisrys" not in fig:
            errors.append(f"rys. {i}: podpis bez \\podpisrys (PAR: podpis PL i EN)")
            print(f"BŁĄD  rys. {i}: podpis nie jest dwujęzyczny")
    tabs_tex = tex + "\n".join(strip_comments(p.read_text(encoding="utf-8")) for p in (P / "generated").glob("tab_*.tex"))
    tabs = re.findall(r"\\begin\{table\}(.*?)\\end\{table\}", tabs_tex, flags=re.S)
    for j, tab in enumerate(tabs, start=1):
        if "\\podpistab" not in tab:
            errors.append(f"tabela {j}: tytuł bez \\podpistab (PAR: tytuł PL i EN)")
            print(f"BŁĄD  tabela {j}: tytuł nie jest dwujęzyczny")
    print(f"ok    rysunków: {len(figs)}, tabel: {len(tabs)}")


def check_bib() -> None:
    bib = read("refs.bib")
    entries = dict(re.findall(r"@\w+\{([^,]+),(.*?)\n\}", bib, flags=re.S))
    tex = "\n".join(strip_comments(f.read_text(encoding="utf-8")) for f in body_files())
    cited = {k.strip() for grp in re.findall(r"\\cite\w*(?:\[[^\]]*\])?\{([^}]+)\}", tex) for k in grp.split(",")}
    missing = sorted(cited - entries.keys())
    if missing:
        errors.append(f"bibliografia: brak wpisów {missing}")
        print(f"BŁĄD  cytowane, a brak w refs.bib: {', '.join(missing)}")
    no_doi = sorted(k for k in cited if k in entries and not re.search(r"\bdoi\s*=", entries[k]))
    if no_doi:
        warnings.append(f"bez DOI: {no_doi}")
        print(f"uwaga cytowane bez DOI (PAR chce DOI, gdy istnieje): {', '.join(no_doi)}")
    print(f"ok    cytowanych pozycji: {len(cited)} (w refs.bib: {len(entries)})")


def check_review_mode() -> None:
    main = strip_comments(read("main.tex"))
    if "\\recenzjatrue" not in main:
        msg = "\\recenzjatrue wyłączone: wersja ostateczna z autorami (do recenzji PAR wysyłać wersję anonimową)"
        warnings.append(msg)
        print("uwaga " + msg)
    else:
        print("ok    wersja do recenzji: autorzy, afiliacje, notki, podziękowania ukryte")


def check_todos(final: bool) -> None:
    n = 0
    for f in [*body_files(), *(P / "metadane").glob("*.tex"), P / "metadane.tex"]:
        c = len(re.findall(r"\\dopisz\{", strip_comments(f.read_text(encoding="utf-8"))))
        if c:
            n += c
            print(f"      {f.relative_to(P)}: {c} × \\dopisz")
    if n:
        msg = f"znaczników \\dopisz: {n}"
        (errors if final else warnings).append(msg)
        print(("BŁĄD  " if final else "uwaga ") + msg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true",
                    help="przed wysłaniem do redakcji: \\dopisz i brak streszczeń to błędy, nie ostrzeżenia")
    a = ap.parse_args()
    check_titles()
    check_abstracts(a.final)
    check_keywords()
    check_length()
    check_figures()
    check_bib()
    check_review_mode()
    check_todos(a.final)
    print(f"\nbłędów: {len(errors)}, ostrzeżeń: {len(warnings)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
