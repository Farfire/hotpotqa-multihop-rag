#!/usr/bin/env python3
"""Answer HotpotQA questions with a local LLM reader over retrieved passages.

Reads `records.jsonl` from compare_contextual.py and, for each requested
condition, prompts a local model (mlx-lm, greedy decoding, $0) with the
question and the passages that configuration retrieved. The reader always sees
the original paragraphs (`title. text`), never index-time context, so answer
differences come from retrieval alone. Two reference conditions bracket the
results: `oracle` (the two gold paragraphs) and `closed_book` (no passages).

Generations are cached by prompt hash, so identical passage lists are answered
once and an interrupted run resumes where it stopped.

.venv/bin/python scripts/answer_contextual.py --records <run>/records.jsonl \\
    --index <plain index> --condition hybrid_base@5 --condition hybrid_inbound@5 \\
    --condition oracle --condition closed_book --out <run>/answers.jsonl
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from rag.answer_metrics import score_answer
from rag.index import VectorIndex

READER_PROMPT = """Answer the question using only the passages below.
Reply with the answer only: a name, date, number or short phrase, or yes/no for a \
yes/no question. Do not explain.

{passages}

Question: {question}
Answer:"""
CLOSED_BOOK_PROMPT = """Answer the question from your own knowledge.
Reply with the answer only: a name, date, number or short phrase, or yes/no for a \
yes/no question. Do not explain.

Question: {question}
Answer:"""


def build_prompt(question: str, documents: list[str]) -> str:
    if not documents:
        return CLOSED_BOOK_PROMPT.format(question=question)
    passages = "\n\n".join(f"[{i}] {d}" for i, d in enumerate(documents, start=1))
    return READER_PROMPT.format(passages=passages, question=question)


def clean(text: str) -> str:
    """First non-empty line, without a leading 'Answer:' or a trailing period."""
    line = next((x.strip() for x in text.splitlines() if x.strip()), "")
    if line.lower().startswith("answer:"):
        line = line[7:].strip()
    return line.rstrip(".").strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True, help="plain index, for passage text")
    p.add_argument(
        "--condition",
        action="append",
        required=True,
        help="config@k (top-k final hits), config@first<k> (reranked top-k), oracle, closed_book",
    )
    p.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    p.add_argument("--max-tokens", type=int, default=24)
    p.add_argument("--limit", type=int, default=None, help="first N questions only (smoke test)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    from mlx_lm import generate, load  # optional dependency (Apple silicon)

    documents = {x.title: x.to_document() for x in VectorIndex.load(args.index).passages}
    records = [json.loads(line) for line in args.records.open()]
    by = {(r["id"], r["config"]): r for r in records}
    questions = list({r["id"]: r for r in records}.values())[: args.limit]

    cache_path = args.out.with_suffix(".cache.jsonl")
    cache = {}
    if cache_path.exists():
        cache = {c["key"]: c for c in map(json.loads, cache_path.open())}
    model, tokenizer = load(args.model)
    cache_file = cache_path.open("a")
    rows, started, generated = [], time.perf_counter(), 0
    for n, q in enumerate(questions, start=1):
        for condition in args.condition:
            if condition == "oracle":
                titles = q["gold_titles"]
            elif condition == "closed_book":
                titles = []
            else:
                config, k = condition.split("@")
                field = "first_hop" if k.startswith("first") else "hits"
                titles = by[(q["id"], config)][field][: int(k.removeprefix("first"))]
            prompt = build_prompt(q["question"], [documents[t] for t in titles])
            key = hashlib.sha256(f"{args.model}\n{prompt}".encode()).hexdigest()
            if key not in cache:
                messages = [{"role": "user", "content": prompt}]
                chat = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False
                )
                t0 = time.perf_counter()
                raw = generate(model, tokenizer, prompt=chat, max_tokens=args.max_tokens)
                cache[key] = {"key": key, "raw": raw, "seconds": time.perf_counter() - t0}
                cache_file.write(json.dumps(cache[key], ensure_ascii=False) + "\n")
                generated += 1
            prediction = clean(cache[key]["raw"])
            rows.append(
                {
                    "id": q["id"],
                    "row": q["row"],
                    "condition": condition,
                    "passages": titles,
                    "prediction": prediction,
                    "answer": q["answer"],
                    "scores": score_answer(prediction, q["answer"]),
                    "gold_in_passages": sum(t in titles for t in q["gold_titles"]),
                    "reader_seconds": cache[key]["seconds"],
                }
            )
        if n % 50 == 0:
            cache_file.flush()
            rate = generated / (time.perf_counter() - started)
            print(f"{n}/{len(questions)} questions, {generated} generations, {rate:.2f}/s", flush=True)
    cache_file.close()
    with args.out.open("w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"wrote {len(rows)} answers; {generated} new generations")


if __name__ == "__main__":
    main()
