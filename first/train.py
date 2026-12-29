"""Fine-tune bge-m3 on the generated questions, and keep the result only if it searches better.

python -m first.train --epochs 1

Four training circulars are set aside for validation. A new model is promoted (models/current.json)
only if it beats the current one on them by MIN_GAIN and by more than chance.
The test set plays no part in that decision.
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from first.evaluate import QUESTIONS, ranks
from first.generate import OUT as GENERATED
from first.generate import VALIDATION
from scout.corpus import read_titles
from scout.passages import OUT as PASSAGES
from scout.search import BASE, CURRENT, Dense, current_model, index_texts

# Validation questions judged bad by reading them next to their paragraph, before any training.
# Reasons: unanswered (the paragraph does not answer it), misread (it gets the paragraph wrong),
# unclear (makes no sense without the paragraph), language (not a proper English question)
DROPPED = Path("first/validation_dropped.csv")
SEED = 0
# smallest mean gain in MRR@10 worth a new model, fixed before the first full training run
MIN_GAIN = 0.02


def split(questions: list[dict], held_out: set[str]) -> tuple[list[dict], list[dict]]:
    """Training and validation questions. A question from a test circular is an error."""
    leaked = {q["circular"] for q in questions} & held_out
    if leaked:
        raise ValueError(f"questions from test circulars: {sorted(leaked)}")
    usable = [q for q in questions if q["question"]]
    train = [q for q in usable if q["circular"] not in VALIDATION]
    return train, [q for q in usable if q["circular"] in VALIDATION]


def read_dropped() -> set[tuple[str, str, str]]:
    with DROPPED.open(encoding="utf-8", newline="") as f:
        return {(r["circular"], r["lang"], r["rz"]) for r in csv.DictReader(f)}


def mrr(model: str, questions: list[dict], passages: list[dict], device: str) -> np.ndarray:
    """MRR@10 of each question, averaged over German and French, searching all circulars."""
    values = []
    for lang in ("de", "fr"):
        docs = [p for p in passages if p["lang"] == lang]
        index = {(p["circular"], p["rz"]): i for i, p in enumerate(docs)}
        gold = [{index[q["circular"], q["rz"]]} for q in questions]
        dense = Dense(index_texts(docs, read_titles()), model, device)
        rank = ranks(dense.scores([q["question"] for q in questions]), gold)
        values.append(np.where(rank <= 10, 1 / rank, 0))
    return np.mean(values, axis=0)


def paragraph_gains(new: np.ndarray, old: np.ndarray, questions: list[dict]) -> np.ndarray:
    """Mean gain per paragraph. Questions from its German and French version are not independent."""
    groups = defaultdict(list)
    for q, gain in zip(questions, new - old, strict=True):
        groups[q["circular"], q["rz"]].append(gain)
    return np.array([np.mean(g) for g in groups.values()])


def lowest_gain(gains: np.ndarray) -> float:
    """Lower end of the 95% bootstrap interval of the mean gain."""
    boot = np.random.default_rng(0).choice(gains, (4000, len(gains)))
    return float(np.percentile(boot.mean(1), 2.5))


def promote(gains: np.ndarray) -> bool:
    return bool(gains.mean() >= MIN_GAIN and lowest_gain(gains) > 0)


def fit(pairs: list[tuple[str, str]], out: Path, args: argparse.Namespace) -> None:
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss

    model = SentenceTransformer(BASE, device=args.device)
    model.max_seq_length = 256
    data = Dataset.from_dict({"anchor": [a for a, _ in pairs], "positive": [b for _, b in pairs]})
    settings = SentenceTransformerTrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        learning_rate=args.lr,
        warmup_steps=0.1,
        batch_sampler="no_duplicates",
        use_cpu=args.device == "cpu",
        save_strategy="no",
        logging_steps=20,
        report_to="none",
        seed=SEED,
    )
    # compares within the whole batch but holds only 4 pairs in memory at a time
    loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=4)
    SentenceTransformerTrainer(model=model, args=settings, train_dataset=data, loss=loss).train()
    model.save_pretrained(str(out))


def main() -> None:
    import mlflow
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=GENERATED)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1, help="for a short trial")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--device", help="default: cuda, mps or cpu, the first there is")
    args = parser.parse_args()
    if args.device is None:
        mps = "mps" if torch.backends.mps.is_available() else "cpu"
        args.device = "cuda" if torch.cuda.is_available() else mps

    passages = [json.loads(line) for line in PASSAGES.open(encoding="utf-8")]
    held_out = {json.loads(line)["circular"] for line in QUESTIONS.open(encoding="utf-8")}
    questions = [json.loads(line) for line in args.questions.open(encoding="utf-8")]
    train, validation = split(questions, held_out)
    texts = dict(
        zip(
            [(p["circular"], p["lang"], p["rz"]) for p in passages],
            index_texts(passages, read_titles()),
            strict=True,
        )
    )
    dropped = read_dropped()
    validation = [q for q in validation if (q["circular"], q["lang"], q["rz"]) not in dropped]
    # a few margin numbers exist in one language only
    validation = [
        q for q in validation if all((q["circular"], x, q["rz"]) in texts for x in ("de", "fr"))
    ]
    # every question is paired with the German and the French version of its passage
    pairs = [
        (q["question"], texts[key])
        for q in train
        for lang in ("de", "fr")
        if (key := (q["circular"], lang, q["rz"])) in texts
    ]

    out = Path("models") / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("scout")
    with mlflow.start_run(run_name=out.name):
        mlflow.log_params({k: str(v) for k, v in vars(args).items()} | {"base": BASE, "seed": SEED})
        mlflow.log_params(
            {
                "pairs": len(pairs),
                "validation_questions": len(validation),
                "validation_dropped": len(dropped),
                "min_gain": MIN_GAIN,
            }
        )
        start = time.time()
        fit(pairs, out, args)
        mlflow.log_metric("train_seconds", time.time() - start)
        current = current_model()
        old = mrr(current, validation, passages, args.device)
        new = mrr(str(out), validation, passages, args.device)
        gains = paragraph_gains(new, old, validation)
        lowest, promoted = lowest_gain(gains), promote(gains)
        metrics = {
            "validation_mrr": new.mean(),
            "current_mrr": old.mean(),
            "gain": gains.mean(),
            "lowest_gain": lowest,
        }
        mlflow.log_metrics(metrics | {"promoted": int(promoted)})
        print(f"validation MRR@10: {current} {old.mean():.3f}, {out} {new.mean():.3f}")
        print(
            f"mean gain {gains.mean():+.3f} over {len(gains)} paragraphs, "
            f"at least {lowest:+.3f} (95% interval), promoted: {promoted}"
        )
        if promoted:
            CURRENT.write_text(json.dumps({"model": str(out), "validation_mrr": new.mean()}))


if __name__ == "__main__":
    main()
