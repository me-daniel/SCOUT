# SCOUT

Semantic Circular Search Over Unstructured Texts: ask in English, get the matching passages from FINMA circulars in German and French, with circular number, margin number and a link to the PDF.

Hobby project. Not an official FINMA tool, not legal advice.

## Setup

```
uv sync
uv run python -m scout.corpus --pdfs     # list the circulars and download the PDFs
uv run python -m scout.passages          # cut them into passages by margin number
uv run python -m first.evaluate --lang de
```

The PDFs and their text are not in this repo, because FINMA allows reproduction only with its written consent. The commands above build everything locally in `data/`.

## How it is tested

- 68 English questions from 11 circulars. The search runs over all 37 current circulars, and the 11 are never used for training.
- The questions and their answers were drafted with Claude Opus 5.6 (Anthropic). A second LLM from another company, OpenAI's Codex, then answered them blind. All 68 answers overlapped, 35 named exactly the same margin numbers. I settled the differences and froze the set before training anything. No expert in financial regulation has reviewed it.
- A second test takes FINMA's official English paragraphs and looks for the same margin number in German and French.
- The baseline to beat is a fair one: BM25 on the question translated to German or French, and off-the-shelf multilingual models.
- Training questions come only from the other 26 circulars and are never used for testing. They are written by a different model family, Muse Glimmer 1.5 30B (Meta, run locally), so that fine-tuning cannot simply learn the style of the test questions.

## Results

Not final yet: the baseline on all 37 circulars is running and nothing has been trained.

Test questions are LLM-drafted; part of any gain may reflect LLM phrasing rather than real user queries.
