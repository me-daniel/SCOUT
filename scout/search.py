"""Search over passages: BM25 and multilingual embeddings."""

import hashlib
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import snowballstemmer

BASE = "BAAI/bge-m3"
CURRENT = Path("models/current.json")  # written by first.train when it promotes a model

STEMMERS = {
    lang: snowballstemmer.stemmer(name)
    for lang, name in {"de": "german", "fr": "french", "en": "english"}.items()
}


def index_texts(passages: list[dict], titles: dict) -> list[str]:
    """What is searched: circular title and section heading in front of the passage."""
    return [f"{titles[p['circular'], p['lang']]}. {p['section']}. {p['text']}" for p in passages]


def tokens(text: str, lang: str) -> list[str]:
    return STEMMERS[lang].stemWords(re.findall(r"\w+", text.lower()))


class BM25:
    def __init__(self, texts: list[str], lang: str, k1: float = 1.2, b: float = 0.75):
        self.lang = lang
        docs = [Counter(tokens(t, lang)) for t in texts]
        self.vocab = {w: i for i, w in enumerate(sorted(set().union(*docs)))}
        tf = np.zeros((len(docs), len(self.vocab)))
        for i, doc in enumerate(docs):
            for word, n in doc.items():
                tf[i, self.vocab[word]] = n
        df = (tf > 0).sum(0)
        idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        length = tf.sum(1, keepdims=True)
        self.weights = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / length.mean()))

    def scores(self, queries: list[str]) -> np.ndarray:
        counts = np.zeros((len(queries), len(self.vocab)))
        for i, query in enumerate(queries):
            for word in tokens(query, self.lang):
                if word in self.vocab:
                    counts[i, self.vocab[word]] += 1
        return counts @ self.weights.T


# e5 models are trained with these prefixes and lose accuracy without them
PREFIXES = {"intfloat/multilingual-e5-base": ("query: ", "passage: ")}


def current_model() -> str:
    return json.loads(CURRENT.read_text())["model"] if CURRENT.exists() else BASE


@lru_cache(maxsize=1)
def load_model(name: str, device: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device)


class Dense:
    def __init__(self, texts: list[str], model: str, device: str = "cpu"):
        self.query_prefix, passage_prefix = PREFIXES.get(model, ("", ""))
        self.model = load_model(model, device)
        # passages take minutes on CPU, so their vectors are kept per model and text
        key = hashlib.sha256("\0".join([model, passage_prefix, *texts]).encode()).hexdigest()
        path = Path(f"data/vectors/{key[:16]}.npy")
        if path.exists():
            self.vectors = np.load(path)
        else:
            self.vectors = self.encode([passage_prefix + t for t in texts])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.vectors)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=16)

    def scores(self, queries: list[str]) -> np.ndarray:
        return self.encode([self.query_prefix + q for q in queries]) @ self.vectors.T
