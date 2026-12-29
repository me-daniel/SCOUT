"""Ask in English, get circular, margin number and PDF link.

python -m scout.app "Can we outsource the compliance function?"
python -m scout.app                    # search page on http://127.0.0.1:8000

Uses the model that first.train promoted last, or bge-m3 if there is none. --model takes any other.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Annotated

import pymupdf
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse

from scout.corpus import pdf_path, read_table, read_titles
from scout.passages import OUT as PASSAGES
from scout.search import Dense, current_model, index_texts

LANGS = ("de", "fr")
PAGE = Path(__file__).with_name("index.html")


def subtitle(first_page: str) -> str:
    """The long official title, printed between the short one and the reference block."""
    found = re.search(
        r"(?:Rundschreiben|Circular) \d{4}/\d+\s*\n(.*?)\n\s*(?:Referenz|Reference):",
        first_page,
        re.DOTALL,
    )
    blocks = re.split(r"\n\s*\n", found[1].strip()) if found else []
    text = " ".join(" ".join(blocks[1:]).split())
    return re.sub(
        r"(?<=[a-zäöüß])- (?=[a-zäöüß])(?!und |oder )", "", text
    )  # words split across lines


def official_title(row: dict) -> str:
    """Short and long title, in English if FINMA has one."""
    lang = "en" if row["title_en"] else "de"
    with pymupdf.open(pdf_path(row["number"], lang)) as pdf:
        long = subtitle(pdf[0].get_text())
    short = row[f"title_{lang}"]
    if long.startswith(short):
        return long
    return f"{short}: {long}" if long else short


class Search:
    def __init__(self, passages: list[dict], table: list[dict], model: str):
        self.model = model
        self.table = {row["number"]: row for row in table}
        self.docs = {x: [p for p in passages if p["lang"] == x] for x in LANGS}
        titles = read_titles()
        self.dense = {x: Dense(index_texts(self.docs[x], titles), model) for x in LANGS}

    def __call__(self, question: str, k: int = 5) -> list[dict]:
        """Best paragraphs. The German and French version of one paragraph are one result."""
        found = {}
        for lang in LANGS:
            scores = self.dense[lang].scores([question])[0]
            for passage, score in zip(self.docs[lang], scores, strict=True):
                key = passage["circular"], passage["rz"]
                hit = found.setdefault(key, {"score": -1.0, "pages": {}})
                hit["score"] = max(hit["score"], float(score))
                hit["pages"][lang] = passage["page"]
        best = sorted(found.items(), key=lambda item: -item[1]["score"])[:k]
        return [self.result(*key, **hit) for key, hit in best]

    def result(self, circular: str, rz: str, score: float, pages: dict[str, int]) -> dict:
        row = self.table[circular]
        return {
            "circular": circular,
            "title": row["title"],
            "rz": rz,
            "score": round(score, 3),
            "pdf": {x: f"{row[f'pdf_{x}']}#page={page}" for x, page in pages.items()},
        }


def create_app(search: Search) -> FastAPI:
    app = FastAPI(title="SCOUT")

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(PAGE)

    @app.get("/search")
    def results(
        q: Annotated[str, Query(min_length=3, max_length=500)],
        k: Annotated[int, Query(ge=1, le=20)] = 5,
    ) -> dict:
        return {"question": q, "model": search.model, "results": search(q, k)}

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", help="leave out to start the search page")
    parser.add_argument("--model", default=current_model())
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if not PASSAGES.exists():
        parser.error(f"{PASSAGES} is missing, run scout.corpus --pdfs and scout.passages first")
    passages = [json.loads(line) for line in PASSAGES.open(encoding="utf-8")]
    table = [row | {"title": official_title(row)} for row in read_table()]
    search = Search(passages, table, args.model)
    if args.question is None:
        import uvicorn

        uvicorn.run(create_app(search), port=args.port)
        return
    for hit in search(args.question):
        print(f"{hit['circular']}  Rz {hit['rz']}  {hit['title']}  ({hit['score']:.2f})")
        for lang, link in hit["pdf"].items():
            print(f"    {lang}  {link}")


if __name__ == "__main__":
    main()
