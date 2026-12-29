# SCOUT

Semantic Circular Search Over Unstructured Texts: ask in English, get the matching paragraph of a FINMA circular in German and French, with circular number, margin number (Rz) and a link to the page in the PDF.

![Search page with the question "Do we have to tell FINMA about a cyber attack, and how fast?"](docs/screenshot.png)

The first hit there, circular 2023/01 Rz 68, is the paragraph with the deadlines for reporting a cyber attack. The search reads only the German and French versions, because 19 of the 37 circulars have no English one.

On 68 test questions the right paragraph comes first for 59% and is in the top 5 for 87%, with the off-the-shelf model bge-m3 that a fresh clone uses. Fine-tuning it brought no measurable gain on these questions. How that was measured, and what it does not show, is [below](#how-it-is-tested).

The chart shows each language searched on its own; the 59% and 87% are for both ranked together.

![Bar chart: right paragraph in the top 5 on 68 English test questions. Keyword search (BM25, translated question): 37% German, 41% French. multilingual-e5-base: 63% German, 74% French. SCOUT (bge-m3): 82% German, 87% French.](docs/top5.png)

Hobby project. Not an official FINMA tool, not legal advice.

## Try it

```
uv sync
uv run python -m scout.corpus --pdfs     # list the circulars and download the PDFs (31 MB)
uv run python -m scout.passages          # cut them into passages by margin number
uv run python -m scout.app "Can we outsource the compliance function?"
uv run python -m scout.app               # search page and API on http://127.0.0.1:8000
```

The first search downloads bge-m3 (about 2 GB) and embeds 5,800 passages, which takes about 15 minutes on a laptop CPU. After that a search takes a fraction of a second.

The API is `GET /search?q=...&k=5`, documented under `/docs`. `--model` takes any sentence-transformers model, by name or folder.

The repo holds the titles, numbers and links of the circulars, but not the PDFs or their text, because FINMA allows reproduction only with its written consent. The commands above build everything locally in `data/`.

## FIRST: Fine-tuning, Indexing, Retrieval Scoring & Tracking

`scout/` is the search, `first/` is the part that tries to make it better:

1. `first.generate`: a local LLM writes one English question per training paragraph.
2. `first.train`: fine-tunes bge-m3 on these pairs and logs parameters and scores to MLflow.
3. The gate: the new model replaces the current one only if MRR@10 on four validation circulars rises by at least 0.02 and the 95% interval of the gain stays above zero. The search then uses it without any other change.
4. `first.evaluate`: scores every model on the frozen test set.

### The gate decision

Settings, seed and the gate's limits were fixed before the run, and there was one run: 551 training questions, one epoch, 2.5 minutes on a MacBook GPU. The decision was committed before the new model was scored on the test set.

| 263 validation questions, MRR@10 | bge-m3 | fine-tuned |
|---|---|---|
| all four circulars | 0.732 | 0.914 |
| 2017/05 | 0.760 | 0.941 |
| 2018/02 | 0.647 | 0.859 |
| 2019/02 | 0.763 | 0.916 |
| 2025/01 | 0.720 | 0.903 |

The table averages over questions, a gain of 0.181. The gate averages over the 146 paragraphs behind them, so that a paragraph with two questions does not count twice: 0.192, with a 95% interval starting at 0.147. **The gate promotes the new model.**

That gain is probably too good. The same language model wrote the training and the validation questions, so the new model may have learned its style as well as the subject. The test questions come from another model family, and on them the gain [did not show up](#before-and-after-fine-tuning).

![The training run in MLflow with its scores and the gate result](docs/mlflow.png)

The questions are also not perfect. In a pilot, about one in five was bad: the paragraph did not answer it, it got the paragraph wrong, or it made no sense alone. For validation, 41 of 306 questions were removed for these reasons before training ([list](first/validation_dropped.csv)), and 2 more dropped out because SCOUT misreads one margin number in the French 2017/05 (36.4 as 36.1). An LLM session read and judged them, not an expert in finance. The training questions were not cleaned.

## How it is tested

- 68 English questions from 11 circulars. The search runs over all 37 current circulars, and the 11 are never used for training.
- A hit is a passage with at least one accepted margin number. 20 of the 68 questions accept more than one, so a hit may hold only part of the answer.
- The questions and their answers were drafted with Claude Opus 5.6 (Anthropic). A second LLM from another company, OpenAI's Codex, then answered them blind. All 68 answers overlapped, 35 named exactly the same margin numbers. The differences were settled by checking the passages again, and the set was frozen before any training. No expert in financial regulation has reviewed it.
- A second test takes FINMA's official English paragraphs and looks for the same margin number in German and French.
- The baseline to beat is a fair one: BM25 on the question translated to German or French, and off-the-shelf multilingual models.
- Training questions come only from the other 26 circulars (22 for training, 4 for validation) and are never used for testing. They are written by a different model family, Muse Glimmer 1.5 30B (Meta, run locally), so that fine-tuning cannot simply learn the style of the test questions.

## Results

### Before any training

The search covers all 37 circulars (about 2,900 passages per language).

68 questions, right passage first / in the top 5:

| System | German | French |
|---|---|---|
| BM25, English question | 3% / 6% | 1% / 10% |
| BM25, translated question | 12% / 37% | 22% / 41% |
| multilingual-e5-base | 41% / 63% | 44% / 74% |
| bge-m3 | 59% / 82% | 60% / 87% |

The search page ranks both languages together: 59% / 87% with bge-m3 (`first.evaluate --lang both`).

With 68 questions these numbers are rough: the 95% interval for bge-m3 in the top 5 is 74-91% in German and 78-94% in French.

589 official English paragraphs, right passage first / in the top 5:

| System | German | French |
|---|---|---|
| BM25, English paragraph | 8% / 20% | 8% / 24% |
| BM25, translated paragraph | 93% / 97% | 92% / 96% |
| multilingual-e5-base | 72% / 84% | 85% / 94% |
| bge-m3 | 96% / 99% | 95% / 99% |

Full paragraphs share their terms with the original, so translation plus BM25 is almost enough there. Short questions in everyday words are the hard case.

### Before and after fine-tuning

The promoted model was scored once on the test set, after the gate had decided. The last column is the difference in MRR@10 per question, with its 95% interval.

| Test | bge-m3, first / top 5 | fine-tuned, first / top 5 | MRR@10 before → after | Difference |
|---|---|---|---|---|
| 68 questions, German | 59% / 82% | 57% / 87% | 0.68 → 0.70 | +0.023 (-0.060 to +0.103) |
| 68 questions, French | 60% / 87% | 53% / 85% | 0.71 → 0.66 | -0.046 (-0.128 to +0.037) |
| 68 questions, both together | 59% / 87% | 54% / 87% | 0.70 → 0.68 | -0.024 (-0.099 to +0.057) |
| 589 paragraphs, German | 96% / 99% | 97% / 100% | 0.98 → 0.98 | +0.007 (-0.001 to +0.014) |
| 589 paragraphs, French | 95% / 99% | 97% / 100% | 0.97 → 0.98 | +0.017 (+0.009 to +0.027) |

On the questions, fine-tuning gained nothing that can be measured: up a little in German, down a little in French and in both together, all within chance. 68 questions can only show large differences, so a small gain or loss may be hidden. But a gain as large as the one on validation (0.192) lies outside all three intervals. On the full paragraphs there is a small gain in French.

The two models also differ in length limit: the fine-tuned one reads at most 256 tokens per text, bge-m3 up to 8,192. Part of the difference may come from that, though it cuts only 58 of the 5,793 passages and none that answers a test question.

So the gate said yes to a model that is not clearly better on questions from another source. The likely reason is that its validation questions came from the same language model as the training questions; the circulars also differ, and this run cannot separate the two. A better gate would use validation questions from a different source. The decision stays as it was made, because changing it now would mean choosing by the test set. The fine-tuned weights are not in the repo, so a fresh clone searches with bge-m3.

Test questions are LLM-drafted; part of any gain may reflect LLM phrasing rather than real user queries.
