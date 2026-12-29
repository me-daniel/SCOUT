"""List FINMA's current circulars and download their PDFs.

    python -m scout.corpus                      write scout/circulars.csv
    python -m scout.corpus --pdfs [NUMBER ...]  also download PDFs to data/pdf/

The PDFs are FINMA's copyright, so the repo only holds the links.
"""

import argparse
import csv
import re
import time
from pathlib import Path

import httpx

SITE = "https://www.finma.ch"
CIRCULARS = (
    "{3009DAA1-E9A3-4CF1-B0F0-8059B9A37AFA}"  # data-source of the list on the circulars page
)
LANGS = ("de", "fr", "en")
TABLE = Path(__file__).with_name("circulars.csv")
PDF_DIR = Path("data/pdf")
FIELDS = ["number", "date", "languages"] + [
    f"{k}_{lang}" for k in ("title", "pdf") for lang in LANGS
]


def fetch_list(client: httpx.Client, lang: str) -> list[dict]:
    r = client.post(f"{SITE}/{lang}/api/search/getresult", data={"ds": CIRCULARS})
    r.raise_for_status()
    result = r.json()
    if len(result["Items"]) != result["Count"]:
        raise RuntimeError(f"{lang}: got {len(result['Items'])} of {result['Count']} circulars")
    return result["Items"]


def parse_title(title: str) -> tuple[str, str]:
    """'2018/03 FINMA Circular "Outsourcing" (21.09.2017)' -> ('2018/03', 'Outsourcing')"""
    number, rest = title.strip().split(maxsplit=1)
    if not re.fullmatch(r"\d{4}/\d{2}", number):
        raise ValueError(f"no circular number in {title!r}")
    rest = re.sub(
        r"^(FINMA[- ]Rundschreiben|Circulaire FINMA|FINMA Circular|Circular FINMA)\s*", "", rest
    )
    rest = re.sub(r"\s*\([\d.]+\)$", "", rest)
    return number, rest.strip(' "«»“”„\u00a0')


def build_rows(lists: dict[str, list[dict]]) -> list[dict]:
    rows = {}
    for lang, items in lists.items():
        for item in items:
            number, title = parse_title(item["Title"])
            row = rows.setdefault(number, {"number": number})
            # Without a translation the site silently serves the German file under the /en/ link.
            # Only OtherLanguageLinks says which versions exist.
            links = {x["Name"].lower(): SITE + x["Url"] for x in item["OtherLanguageLinks"]}
            if lang not in links:
                continue
            row["date"] = "-".join(reversed(item["Date"].split(".")))
            row[f"title_{lang}"] = title
            row[f"pdf_{lang}"] = links[lang]
    for row in rows.values():
        row["languages"] = " ".join(x for x in LANGS if f"pdf_{x}" in row)
    return sorted(rows.values(), key=lambda r: r["number"])


def read_titles() -> dict[tuple[str, str], str]:
    return {(r["number"], x): r[f"title_{x}"] for r in read_table() for x in ("de", "fr", "en")}


def read_table() -> list[dict]:
    with TABLE.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def pdf_path(number: str, lang: str) -> Path:
    return PDF_DIR / f"{number.replace('/', '-')}_{lang}.pdf"


def download(client: httpx.Client, rows: list[dict]) -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for row in rows:
        for lang in row["languages"].split():
            path = pdf_path(row["number"], lang)
            if path.exists():
                continue
            r = client.get(row[f"pdf_{lang}"])
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise RuntimeError(f"{r.url} is not a PDF")
            path.write_bytes(r.content)
            time.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pdfs", nargs="*", metavar="NUMBER", help="download all PDFs, or only these"
    )
    args = parser.parse_args()
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        rows = build_rows({lang: fetch_list(client, lang) for lang in LANGS})
        with TABLE.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        counts = ", ".join(f"{sum(x in r['languages'].split() for r in rows)} {x}" for x in LANGS)
        print(f"{len(rows)} circulars ({counts}) -> {TABLE}")
        if args.pdfs is not None:
            download(client, [r for r in rows if not args.pdfs or r["number"] in args.pdfs])


if __name__ == "__main__":
    main()
