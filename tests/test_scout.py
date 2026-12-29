import json

import httpx
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from first import generate
from first.evaluate import join, paired, ranks
from first.generate import ask, training_passages
from first.train import paragraph_gains, promote, split
from scout.app import Search, create_app, subtitle
from scout.corpus import build_rows, parse_title
from scout.passages import Mark, Passage, main_run, parse, read_image
from scout.search import BM25


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ('2018/03 FINMA Circular "Outsourcing" (21.09.2017)', ("2018/03", "Outsourcing")),
        ("2015/02 Circulaire FINMA Risque (07.12.2017) ", ("2015/02", "Risque")),
    ],
)
def test_parse_title(title, expected):
    assert parse_title(title) == expected


def test_german_file_under_english_link_is_not_an_english_version():
    item = {
        "Title": '2019/02 FINMA-Rundschreiben "Zinsrisiken" (20.06.2018)',
        "Date": "20.06.2018",
        "Link": "/en/x.pdf",
        "OtherLanguageLinks": [
            {"Name": "DE", "Url": "/de/x.pdf"},
            {"Name": "FR", "Url": "/fr/x.pdf"},
        ],
    }
    (row,) = build_rows({"de": [item], "fr": [item], "en": [item]})
    assert row["languages"] == "de fr"
    assert "title_en" not in row


def test_line_joining():
    lines = ["Die Geschäfts-", "tätigkeit im Privat-", "und Firmengeschäft"]
    assert Passage("1", 1, "", lines).text == "Die Geschäftstätigkeit im Privat- und Firmengeschäft"


def marks(*numbers):
    return [Mark(i, rz, 1) for i, rz in enumerate(numbers)]


def test_main_run_skips_contents_and_annex():
    found = marks("1", "3–5", "9", "1", "2", "2.1", "3", "4", "5", "1", "2")
    kept, notes, end = main_run(found)
    assert [m.rz for m in kept] == ["1", "2", "2.1", "3", "4", "5"]
    assert end is found[9]
    assert "annex" in notes[-1]


def test_main_run_accepts_repealed_gap_but_not_stray_number():
    kept, _, _ = main_run(marks("1", "2", "612", "3", "10", "11"))
    assert [m.rz for m in kept] == ["1", "2", "3", "10", "11"]


def number_image(text):
    page = pymupdf.open().new_page(width=40, height=16)
    page.insert_text((3, 12), text, fontname="helv", fontsize=8)
    return page.get_pixmap(dpi=190)


@pytest.mark.parametrize("text", ["1", "7", "10", "18.1", "36.3*", "68", "88", "105", "114*"])
def test_read_image(text):
    assert read_image(number_image(text)).rstrip("*") == text.rstrip("*")


def test_parse_with_image_numbers(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((85, 150), "I. Purpose", fontname="hebo", fontsize=12)
    for i, text in enumerate(["First rule of the text.", "Second rule of the text."]):
        y = 180 + 40 * i
        page.insert_text((85, y), text, fontsize=10)
        box = pymupdf.Rect(515, y - 9, 535, y - 1)
        page.insert_image(box, pixmap=number_image(str(i + 1)))
    doc.save(tmp_path / "x.pdf")
    passages, _ = parse(tmp_path / "x.pdf")
    assert [(p.rz, p.section, p.text) for p in passages] == [
        ("1", "I. Purpose", "First rule of the text."),
        ("2", "I. Purpose", "Second rule of the text."),
    ]


def test_parse_starred_ranges_but_not_sample_forms(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    rules = [("1", 0.88), ("2*", 0.88), ("3*-12*", 0.82), ("13", 0.88)]
    for i, (number, x) in enumerate(rules):
        page.insert_text((85, 150 + 40 * i), f"Rule number {i}.", fontsize=11)
        page.insert_text((page.rect.width * x, 150 + 40 * i), number, fontsize=11)
    form = doc.new_page(width=842, height=595)
    form.insert_text((750, 200), "612", fontsize=11)
    doc.save(tmp_path / "x.pdf")
    passages, _ = parse(tmp_path / "x.pdf")
    assert [p.rz for p in passages] == ["1", "2", "3-12", "13"]
    assert passages[2].text == "Rule number 2."


def test_bm25_and_ranks():
    bm25 = BM25(["Banken und Risiken", "Versicherungen melden Vorfälle", "Banken"], "de")
    scores = bm25.scores(["Vorfall bei Versicherung", "nichts"])
    assert scores[0].argmax() == 1
    # no overlap at all: every passage ties, which must not count as a hit
    assert ranks(scores, [{1}, {0}]).tolist() == [1, 3]
    assert ranks(np.array([[3.0, 2.0, 1.0]]), [{1, 2}]).tolist() == [2]
    # two correct passages tied at the top are a hit, a wrong one tied with them is not
    assert ranks(np.array([[3.0, 3.0, 1.0]]), [{0, 1}]).tolist() == [1]
    assert ranks(np.array([[3.0, 3.0, 3.0]]), [{0, 1}]).tolist() == [2]


def test_join_keeps_the_better_language():
    docs = {
        "de": [{"circular": "a", "rz": "1"}, {"circular": "a", "rz": "2"}],
        "fr": [{"circular": "a", "rz": "2"}, {"circular": "a", "rz": "3"}],
    }
    scores = {"de": np.array([[0.5, 0.1]]), "fr": np.array([[0.9, 0.3]])}
    joined, index = join(scores, docs)
    assert index == {("a", "1"): 0, ("a", "2"): 1, ("a", "3"): 2}
    assert joined.tolist() == [[0.5, 0.9, 0.3]]


def test_training_passages_leave_out_test_circulars():
    row = {"rz": "1", "text": "x" * 100}
    passages = [row | {"circular": c, "lang": x} for c in "AB" for x in ("de", "fr", "en")]
    assert {(p["circular"], p["lang"]) for p in training_passages(passages, {"A"})} == {
        ("B", "de"),
        ("B", "fr"),
    }


def test_validation_passages_come_first():
    row = {"lang": "de", "text": "x" * 100}
    passages = [row | {"circular": c, "rz": str(i)} for i in range(5) for c in ("B", "2019/02")]
    order = [p["circular"] for p in training_passages(passages, set())]
    assert order == ["2019/02"] * 5 + ["B"] * 5


@pytest.mark.parametrize(
    ("content", "finish", "expected"),
    [("Who signs?", "stop", "Who signs?"), ("SKIP", "stop", None), ("Who is?", "length", None)],
)
def test_ask_keeps_only_finished_questions(content, finish, expected):
    choice = {"message": {"content": content}, "finish_reason": finish}
    reply = {"choices": [choice], "usage": {"completion_tokens": 5}}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
    passage = {"circular": "B", "lang": "de", "rz": "1", "section": "", "text": "x"}
    with httpx.Client(transport=transport, base_url="http://x") as client:
        assert ask(client, passage)["question"] == expected


def test_split_keeps_circulars_apart():
    rows = [{"circular": c, "question": "Who?"} for c in ("2019/02", "2024/01")]
    train, validation = split([*rows, {"circular": "2024/01", "question": None}], {"2018/03"})
    assert [q["circular"] for q in train] == ["2024/01"]
    assert [q["circular"] for q in validation] == ["2019/02"]
    with pytest.raises(ValueError, match="2018/03"):
        split([{"circular": "2018/03", "question": "Who?"}], {"2018/03"})


def test_only_a_clear_and_large_enough_gain_is_promoted():
    noise = np.array([0.3, -0.3] * 25)
    assert promote(np.full(50, 0.1))
    assert not promote(np.full(50, 0.01))  # certain but too small
    assert not promote(noise + 0.03)  # large enough but could be chance


def test_german_and_french_question_on_one_paragraph_count_once():
    keys = [("2017/05", "1"), ("2017/05", "1"), ("2017/05", "2")]
    questions = [{"circular": c, "rz": rz} for c, rz in keys]
    gains = paragraph_gains(np.array([1, 0.5, 0.25]), np.array([0, 0.5, 0]), questions)
    assert gains.tolist() == [0.5, 0.25]


def test_search_joins_languages_and_returns_links_without_text(monkeypatch):
    class FakeDense:
        def __init__(self, texts, model):
            self.texts = texts

        def scores(self, queries):
            return np.array([[float("best" in t) for t in self.texts]])

    monkeypatch.setattr("scout.app.Dense", FakeDense)
    key = {"circular": "2018/03", "section": "I"}
    passages = [
        key | {"lang": "de", "rz": "1", "page": 3, "text": "other"},
        key | {"lang": "de", "rz": "2", "page": 4, "text": "other"},
        key | {"lang": "fr", "rz": "2", "page": 5, "text": "best"},
    ]
    row = {"number": "2018/03", "title": "Auslagerung"}
    table = [row | {"pdf_de": "https://x/de.pdf", "pdf_fr": "https://x/fr.pdf"}]
    client = TestClient(create_app(Search(passages, table, "some-model")))

    reply = client.get("/search", params={"q": "outsourcing", "k": 1}).json()
    assert reply["model"] == "some-model"
    assert reply["results"] == [
        {
            "circular": "2018/03",
            "title": "Auslagerung",
            "rz": "2",
            "score": 1.0,
            "pdf": {"de": "https://x/de.pdf#page=4", "fr": "https://x/fr.pdf#page=5"},
        }
    ]
    assert client.get("/search", params={"q": ""}).status_code == 422
    assert "SCOUT" in client.get("/").text


def test_long_title_is_read_from_the_first_page():
    page = "www.finma.ch \n \nCircular 2017/6 \nShort \n \nLong title \nin two li- \nnes \n \n \nReference: \nx"
    assert subtitle(page) == "Long title in two lines"
    assert subtitle("no title page") == ""


def test_generation_stops_when_no_reply_is_usable_and_asks_again(tmp_path, monkeypatch):
    passage = {"circular": "2019/02", "lang": "de", "rz": "1", "section": "", "text": "x" * 80}
    (tmp_path / "passages.jsonl").write_text(json.dumps(passage) + "\n")
    monkeypatch.setattr(generate, "PASSAGES", tmp_path / "passages.jsonl")
    monkeypatch.setattr(generate, "OUT", tmp_path / "generated.jsonl")
    monkeypatch.setattr("sys.argv", ["generate"])
    row = {"circular": "2019/02", "lang": "de", "rz": "1", "tokens": 9}

    monkeypatch.setattr(generate, "ask", lambda *_: row | {"question": None, "finish": "length"})
    with pytest.raises(SystemExit, match="no question"):
        generate.main()
    monkeypatch.setattr(generate, "ask", lambda *_: row | {"question": "Who?", "finish": "stop"})
    generate.main()
    generate.main()  # already answered, nothing is added
    lines = (tmp_path / "generated.jsonl").read_text().splitlines()
    assert [json.loads(line)["question"] for line in lines] == [None, "Who?"]


def test_paired_difference_compares_query_by_query():
    old = np.array([2, 7, 1, 20])
    better = paired(np.array([1, 1, 1, 1]), old)
    assert better["hit@1"][0] == 0.75
    assert better["hit@5"][0] == 0.5
    assert paired(old, old)["MRR@10"] == (0, 0, 0)
