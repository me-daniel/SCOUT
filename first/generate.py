"""Write one English training question per German or French passage, with a local model.

llama-server -m MODEL.gguf -c 16384 -np 4 --port 8089
python -m first.generate --limit 50

Passages from the test circulars are never used. Finished questions are kept, so a stopped run
continues where it left off.
"""

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from first.evaluate import QUESTIONS
from scout.passages import OUT as PASSAGES

OUT = Path("data/generated.jsonl")
# questions on these only decide whether a trained model is better: two circulars on banks, one on
# insurers, one on securities trading
VALIDATION = {"2019/02", "2017/05", "2018/02", "2025/01"}
PROMPT = """You write search questions for people who work at a Swiss bank or insurer.

Below is one paragraph from a FINMA circular, section "{section}". Write one question in English that this \
paragraph answers.
- Ask what someone would really type before they know the rule. Do not mention the paragraph, the \
circular or a margin number.
- Use everyday words. Do not translate the paragraph's own phrases one by one.
- The question must make sense without seeing the paragraph. Do not write "this" or "these" for \
something only the paragraph names.
- At most 25 words. Reply with the question only.
- If the paragraph has no rule or fact worth asking about, or only states a purpose or scope or points \
to other sections, reply with SKIP.

Paragraph:
{text}"""


def training_passages(passages: list[dict], held_out: set[str]) -> list[dict]:
    """German and French passages with enough text in a fixed random order, validation first."""
    usable = [
        p
        for p in passages
        if p["lang"] in ("de", "fr") and p["circular"] not in held_out and len(p["text"]) >= 80
    ]
    random.Random(0).shuffle(usable)
    return sorted(usable, key=lambda p: p["circular"] not in VALIDATION)


def ask(client: httpx.Client, passage: dict) -> dict:
    prompt = PROMPT.format(section=passage["section"], text=passage["text"])
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 400,  # includes the thinking, which this model cannot switch off
        "temperature": 0.7,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    reply = client.post("/v1/chat/completions", json=body).raise_for_status().json()
    choice = reply["choices"][0]
    question = (choice["message"]["content"] or "").strip().strip('"')
    if choice["finish_reason"] != "stop" or not question.endswith("?"):
        question = None  # skipped, cut off or not a question
    key = {k: passage[k] for k in ("circular", "lang", "rz")}
    return key | {
        "question": question,
        "finish": choice["finish_reason"],
        "tokens": reply["usage"]["completion_tokens"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="stop after this many passages in total")
    parser.add_argument("--minutes", type=float, default=25, help="stop after this long")
    parser.add_argument("--url", default="http://127.0.0.1:8089")
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()

    held_out = {json.loads(line)["circular"] for line in QUESTIONS.open(encoding="utf-8")}
    passages = [json.loads(line) for line in PASSAGES.open(encoding="utf-8")]
    done = set()
    if OUT.exists():
        rows = map(json.loads, OUT.open(encoding="utf-8"))
        # a cut-off reply is asked again
        done = {(r["circular"], r["lang"], r["rz"]) for r in rows if r["finish"] == "stop"}
    todo = training_passages(passages, held_out)[: args.limit]
    todo = [p for p in todo if (p["circular"], p["lang"], p["rz"]) not in done]

    start, tokens, kept, count = time.time(), 0, 0, 0
    with (
        httpx.Client(base_url=args.url, timeout=120) as client,
        ThreadPoolExecutor(args.parallel) as pool,
        OUT.open("a", encoding="utf-8") as f,
    ):
        for i in range(0, len(todo), 32):
            if time.time() - start > args.minutes * 60:
                break
            for job in as_completed([pool.submit(ask, client, p) for p in todo[i : i + 32]]):
                row = job.result()
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                count, kept = count + 1, kept + (row["question"] is not None)
                tokens += row["tokens"]
            if not kept:
                raise SystemExit(f"no question from the first {count} passages, check the model")
    seconds = time.time() - start
    print(f"{count} passages, {kept} questions, {seconds:.0f} s, {tokens / seconds:.0f} tokens/s")
    print(f"{len(todo) - count} passages left")


if __name__ == "__main__":
    main()
