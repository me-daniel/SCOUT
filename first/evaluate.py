"""Score retrieval on two test sets, against the German and the French passages.

questions    English questions, drafted with an LLM and answered blind by a second one
paragraphs   official English paragraphs, to be matched to the same Rz in the original

Circulars that have a question are the test circulars. Both sets come only from them and they
are never used for training. The search always runs over all circulars.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scout.corpus import read_titles
from scout.passages import OUT
from scout.search import BASE, BM25, Dense, index_texts

QUESTIONS = Path(__file__).with_name("questions.jsonl")
# the safetensors conversions, because the main branch only has an old pickle checkpoint
TRANSLATORS = {
    "de": ("Helsinki-NLP/opus-mt-en-de", "0012d6d6ff4b4dd06bee042d3294295f0e587abd"),
    "fr": ("Helsinki-NLP/opus-mt-en-fr", "c96fcd7f38a4c0d1ac9b61e255b47f3f7ff55e5e"),
}
MODELS = ("intfloat/multilingual-e5-base", "BAAI/bge-m3")


def translate(texts: list[str], lang: str) -> list[str]:
    """Translate from English. Results are kept in data/, because this is the slow part."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    path = Path(f"data/translated_{lang}.json")
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = sorted({t for t in texts if t not in known}, key=len)
    if todo:
        name, revision = TRANSLATORS[lang]
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        model = AutoModelForSeq2SeqLM.from_pretrained(name, revision=revision, use_safetensors=True)
        for i in range(0, len(todo), 16):
            batch = tokenizer(todo[i : i + 16], return_tensors="pt", padding=True, truncation=True)
            output = model.generate(**batch, max_length=512, num_beams=4)
            decoded = tokenizer.batch_decode(output, skip_special_tokens=True)
            known |= dict(zip(todo[i : i + 16], decoded, strict=True))
            path.write_text(json.dumps(known, ensure_ascii=False, indent=1), encoding="utf-8")
    return [known[t] for t in texts]


def ranks(scores: np.ndarray, gold: list[set[int]]) -> np.ndarray:
    """Rank of the first correct passage. Ties with wrong passages count against the system."""
    result = []
    for row, g in zip(scores, gold, strict=True):
        correct = row[list(g)]
        best = correct.max()
        result.append(1 + (row >= best).sum() - (correct == best).sum())
    return np.array(result)


def join(
    scores: dict[str, np.ndarray], docs: dict[str, list[dict]]
) -> tuple[np.ndarray, dict[tuple[str, str], int]]:
    """Rank German and French together, as the search page does: a paragraph's better version counts."""
    index = {}
    for passages in docs.values():
        for p in passages:
            index.setdefault((p["circular"], p["rz"]), len(index))
    joined = np.full((len(next(iter(scores.values()))), len(index)), -np.inf)
    for lang, values in scores.items():
        for i, p in enumerate(docs[lang]):
            column = index[p["circular"], p["rz"]]
            joined[:, column] = np.maximum(joined[:, column], values[:, i])
    return joined, index


def report(name: str, rank: np.ndarray) -> dict:
    boot = np.random.default_rng(0).choice(rank, (2000, len(rank)))
    low, high = np.percentile((boot <= 5).mean(1), [2.5, 97.5])
    print(
        f"  {name:34} hit@1 {(rank <= 1).mean():.2f}  hit@5 {(rank <= 5).mean():.2f} "
        f"[{low:.2f}-{high:.2f}]  MRR@10 {np.where(rank <= 10, 1 / rank, 0).mean():.2f}"
    )
    return {"system": name, "ranks": rank.tolist()}


def paired(new: np.ndarray, old: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """Mean difference per query between two systems, with its 95% bootstrap interval."""
    measures = {
        "hit@1": lambda rank: (rank <= 1).astype(float),
        "hit@5": lambda rank: (rank <= 5).astype(float),
        "MRR@10": lambda rank: np.where(rank <= 10, 1 / rank, 0),
    }
    result = {}
    for name, measure in measures.items():
        gain = measure(new) - measure(old)
        boot = np.random.default_rng(0).choice(gain, (4000, len(gain))).mean(1)
        low, high = np.percentile(boot, [2.5, 97.5])
        result[name] = (float(gain.mean()), float(low), float(high))
    return result


def print_paired(model: str, new: np.ndarray, old: np.ndarray) -> None:
    print(f"  {model} minus {BASE}:")
    for measure, (gain, low, high) in paired(new, old).items():
        print(f"    {measure:7} {gain:+.3f} [{low:+.3f} to {high:+.3f}]")


def score_both(passages: list[dict], questions: list[dict], model: str | None) -> list[dict]:
    """The questions on both languages at once. Only for embeddings: BM25 scores of two
    languages are not on one scale."""
    docs = {x: [p for p in passages if p["lang"] == x] for x in TRANSLATORS}
    titles = read_titles()
    queries = [q["question"] for q in questions]
    print(f"questions, English -> de and fr together: {len(queries)} queries")
    found, results = {}, []
    for name in (*MODELS, *filter(None, [model])):
        scores = {x: Dense(index_texts(docs[x], titles), name).scores(queries) for x in docs}
        joined, index = join(scores, docs)
        gold = [{index[q["circular"], rz] for rz in q["rz"]} for q in questions]
        found[name] = ranks(joined, gold)
        results.append({"set": "questions", "lang": "both", **report(name, found[name])})
    if model:
        print_paired(model, found[model], found[BASE])
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["de", "fr", "both"], required=True)
    parser.add_argument("--model", help="also score this fine-tuned model")
    args = parser.parse_args()
    lang = args.lang

    passages = [json.loads(line) for line in OUT.open(encoding="utf-8")]
    questions = [json.loads(line) for line in QUESTIONS.open(encoding="utf-8")]
    out = Path(f"data/eval_{lang}.json")
    if lang == "both":
        results = score_both(passages, questions, args.model)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    held_out = {q["circular"] for q in questions}
    english = [p for p in passages if p["lang"] == "en" and p["circular"] in held_out]
    sets = {
        "questions": (
            [q["question"] for q in questions],
            [{(q["circular"], rz) for rz in q["rz"]} for q in questions],
        ),
        "paragraphs": ([p["text"] for p in english], [{(p["circular"], p["rz"])} for p in english]),
    }
    results = []
    docs = [p for p in passages if p["lang"] == lang]
    texts = index_texts(docs, read_titles())
    index = {(p["circular"], p["rz"]): i for i, p in enumerate(docs)}
    bm25 = BM25(texts, lang)
    dense = {m: Dense(texts, m) for m in (*MODELS, *filter(None, [args.model]))}
    for name, (queries, keys) in sets.items():
        usable = [i for i, k in enumerate(keys) if k & index.keys()]
        queries = [queries[i] for i in usable]
        gold = [{index[k] for k in keys[i] & index.keys()} for i in usable]
        print(f"{name}, English -> {lang}: {len(queries)} queries, {len(docs)} passages")
        translated = translate(queries, lang)
        systems = {
            "BM25, English query": bm25.scores(queries),
            "BM25, translated query": bm25.scores(translated),
        }
        systems |= {m: d.scores(queries) for m, d in dense.items()}
        for system, scores in systems.items():
            entry = report(system, ranks(scores, gold))
            results.append({"set": name, "lang": lang, **entry})
            if system == "BM25, translated query" and name == "questions":
                results[-1]["translated"] = translated
        if args.model:
            print_paired(args.model, *(ranks(systems[m], gold) for m in (args.model, BASE)))
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
