"""Cut circular PDFs into passages, one per margin number (Randziffer, Rz).

python -m scout.passages 2018/03 2023/01    write data/passages.jsonl (default: all circulars)
"""

import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import pymupdf

from scout.corpus import pdf_path, read_table

OUT = Path("data/passages.jsonl")
MARK = re.compile(r"(\d{1,3})(?:\.(\d{1,2}))?(?:\s*[-–]\s*(\d{1,3})(?:\.\d{1,2})?)?\s*\*{0,2}")
RANGE = re.compile(r"\d{1,3}\*?\s*[-–]\s*\d{1,3}\*?")
MARGIN, RANGE_MARGIN = 0.835, 0.815  # share of the page width where the margin column starts
REPEALED = re.compile(r"(aufgehoben|abrogés?|abrogée?s?|repealed|abrogated)\W*", re.IGNORECASE)


@dataclass
class Mark:
    y: float
    rz: str
    page: int
    from_image: bool = False

    @property
    def main(self) -> int:
        return int(MARK.fullmatch(self.rz)[1])

    @property
    def last(self) -> int:
        return int(MARK.fullmatch(self.rz)[3] or self.main)


@dataclass
class Passage:
    rz: str
    page: int
    section: str
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        out = ""
        for line in self.lines:
            hyphenated = re.search(r"[a-zà-ÿ]-$", out) and re.match(r"[a-zà-ÿ]", line)
            if hyphenated and not re.match(r"(und|oder|bzw|et|ou|and|or)\b", line):
                out = out[:-1] + line
            else:
                out = f"{out} {line}".strip()
        return out


def margin_start(text: str) -> float:
    """Ranges such as 100*-104* are wider, so they start further left."""
    return RANGE_MARGIN if RANGE.fullmatch(text.strip()) else MARGIN


# --- margin numbers -----------------------------------------------------------------------------


def ink_of(pix: pymupdf.Pixmap) -> np.ndarray:
    grey = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.Pixmap(pix, 0) if pix.alpha else pix)
    pixels = np.frombuffer(grey.samples, np.uint8).reshape(grey.height, grey.stride)
    return 1 - pixels[:, : grey.width] / 255


def shape(ink: np.ndarray) -> tuple[np.ndarray, float]:
    """Crop to the ink and scale to a fixed grid. Also returns width / height of the ink."""
    rows, cols = np.where(ink.max(1) > 0.4)[0], np.where(ink.max(0) > 0.4)[0]
    if not len(rows):
        return np.zeros((16, 40)), 0.0
    ink = ink[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    y = np.linspace(0, ink.shape[0] - 1, 16)
    x = np.linspace(0, ink.shape[1] - 1, 40)
    grid = np.array([np.interp(x, np.arange(ink.shape[1]), row) for row in ink])
    grid = np.array([np.interp(y, np.arange(ink.shape[0]), col) for col in grid.T]).T
    grid = grid - grid.mean()
    return grid / (np.linalg.norm(grid) + 1e-9), ink.shape[1] / ink.shape[0]


@cache
def candidates() -> tuple[list[str], np.ndarray, np.ndarray]:
    numbers = [str(n) for n in range(1, 620)]
    numbers += [f"{n}.{k}" for n in range(1, 130) for k in range(1, 10)]
    texts = [n + star for n in numbers for star in ("", "*")]
    # all on one sheet, 20 per row, in cells of 48 x 24 pt = 100 x 50 pixels
    page = pymupdf.open().new_page(width=20 * 48, height=(len(texts) // 20 + 1) * 24)
    writer, font = pymupdf.TextWriter(page.rect), pymupdf.Font("helv")
    for i, text in enumerate(texts):
        writer.append((i % 20 * 48 + 5, i // 20 * 24 + 18), text, font=font, fontsize=12)
    writer.write_text(page)
    sheet = ink_of(page.get_pixmap(dpi=150))
    cells = [(i // 20 * 50, i % 20 * 100) for i in range(len(texts))]
    shapes = [shape(sheet[y : y + 50, x : x + 100]) for y, x in cells]
    return texts, np.array([s[0].ravel() for s in shapes]), np.array([s[1] for s in shapes])


def read_image(pix: pymupdf.Pixmap) -> str:
    """Read a margin number that was saved as an image, by comparing it with rendered numbers."""
    grid, ratio = shape(ink_of(pix))
    texts, grids, ratios = candidates()
    score = grids @ grid.ravel() - 0.5 * np.abs(np.log((ratio + 1e-9) / ratios))
    return texts[int(score.argmax())]


def page_marks(page: pymupdf.Page, lines: list[tuple]) -> list[Mark]:
    width, height, number = page.rect.width, page.rect.height, page.number + 1
    if width > height:  # landscape pages are sample forms, their numbers are not margin numbers
        return []
    marks = []
    for x0, y0, _, y1, text, *_ in lines:
        rz = re.sub(r"[\s*]", "", text)
        if x0 > width * margin_start(text) and y1 < height * 0.94 and MARK.fullmatch(rz):
            marks.append(Mark(y0, rz, number))
    # Many circulars were saved with the margin numbers turned into small images.
    # Repealed numbers can be stacked on one spot, so each spot is read once.
    spots = {tuple(round(v) for v in i["bbox"]): i["bbox"] for i in page.get_image_info()}
    for x0, y0, x1, y1 in spots.values():
        in_margin = x0 > width * MARGIN and height * 0.1 < y0 and y1 < height * 0.94
        if in_margin and x1 - x0 < 30 and 3 < y1 - y0 < 15:
            # rendered from the page, because the stored image lacks its transparency mask
            rz = read_image(page.get_pixmap(clip=(x0, y0, x1, y1), dpi=200)).rstrip("*")
            marks.append(Mark(y0, rz, number, from_image=True))
    return sorted(marks, key=lambda m: m.y)


def run_from(marks: list[Mark]) -> tuple[list[Mark], list[str], Mark | None]:
    """Follow the numbering from marks[0] until it restarts at 1 (an annex)."""
    kept, notes, last = [], [], 0
    for i, mark in enumerate(marks):
        sub = "." in mark.rz
        if mark.main == 1 and not sub and last > 0:
            return kept, [*notes, f"p{mark.page}: annex numbering starts, not used"], mark
        following = marks[i + 1].main if i + 1 < len(marks) else mark.last + 1
        gap = mark.main - last
        if gap == 1 or (sub and gap == 0):
            pass
        elif gap > 1 and following in (mark.last, mark.last + 1):
            notes.append(f"p{mark.page}: jump from {last} to {mark.rz}")
        else:
            notes.append(f"p{mark.page}: ignored {mark.rz} after {last}")
            continue
        kept.append(mark)
        last = mark.last
    return kept, notes, None


def main_run(marks: list[Mark]) -> tuple[list[Mark], list[str], Mark | None]:
    """The table of contents and annexes also have numbers. The main text is the longest run."""
    runs = [run_from(marks[i:]) for i, m in enumerate(marks) if m.main == 1 and "." not in m.rz]
    return max(runs, key=lambda run: len(run[0]), default=([], [], None))


# --- text ---------------------------------------------------------------------------------------


def page_lines(page: pymupdf.Page) -> list[tuple]:
    """Lines as (x0, y0, x1, y1, text, size, bold), with margin numbers kept apart."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            parts = [[], []]
            for span in line["spans"]:
                if span["text"].strip():
                    in_margin = span["bbox"][0] > page.rect.width * margin_start(span["text"])
                    in_margin = in_margin and re.fullmatch(r"[\d.*–\- ]+", span["text"])
                    parts[bool(in_margin)].append(span)
            for spans in parts:
                if not spans:
                    continue
                size = max(s["size"] for s in spans)
                # smaller spans inside a line are footnote references
                spans = [s for s in spans if s["size"] > size - 2]
                box = pymupdf.Rect(spans[0]["bbox"])
                for span in spans[1:]:
                    box |= span["bbox"]
                text = " ".join("".join(s["text"] for s in spans).split())
                out.append((*box, text, size, all("Bold" in s["font"] for s in spans)))
    return out


def parse(path: Path) -> tuple[list[Passage], list[str]]:
    doc = pymupdf.open(path)
    pages = [(page, page_lines(page)) for page in doc]
    all_marks = [m for page, lines in pages for m in page_marks(page, lines)]
    marks, notes, end = main_run(all_marks)
    if not marks:
        return [], ["no margin numbers"]
    pages = pages[marks[0].page - 1 :]

    sizes = Counter()
    for _, lines in pages:
        for line in lines:
            sizes[round(line[5])] += len(line[4])
    body = sizes.most_common(1)[0][0]

    passages, section, pending = [], "", []
    current, heading_open = None, False
    for page, lines in pages:
        number, height = page.number + 1, page.rect.height
        here = [m for m in marks if m.page == number]
        events = [(m.y - 3, 0, m) for m in here]
        events += [
            (x[1], 1, x)
            for x in lines
            if x[0] < page.rect.width * margin_start(x[4]) and height * 0.09 < x[1] < height * 0.94
        ]
        for y, kind, item in sorted(events, key=lambda e: e[:2]):
            if end and (number, y) >= (end.page, end.y - 3):
                return passages, notes
            if kind == 0:
                current = Passage(item.rz, number, section, pending)
                passages.append(current)
                pending, heading_open = [], False
                continue
            text, size, bold = item[4:]
            if size < body - 1.2:  # footnotes
                continue
            if (bold or size > body + 1.4) and re.search(r"\w", text):
                section = f"{section} {text}" if heading_open else text
                heading_open, current, pending = True, None, []
            elif current:
                current.lines.append(text)
            else:  # an unnumbered lead-in such as "This circular applies to:"
                heading_open = False
                pending.append(text)
    return passages, notes


def main() -> None:
    wanted = sys.argv[1:]
    jobs = [
        (row["number"], lang)
        for row in read_table()
        if not wanted or row["number"] in wanted
        for lang in row["languages"].split()
    ]
    OUT.parent.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool, OUT.open("w", encoding="utf-8") as f:
        parsed = pool.map(parse, [pdf_path(*job) for job in jobs])
        for (number, lang), (passages, notes) in zip(jobs, parsed, strict=True):
            kept = [p for p in passages if p.text and not REPEALED.fullmatch(p.text)]
            for p in kept:
                record = {"circular": number, "lang": lang, "rz": p.rz}
                record |= {"page": p.page, "section": p.section, "text": p.text}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"{number} {lang}: {len(kept)} passages", *notes, sep="\n    ")


if __name__ == "__main__":
    main()
