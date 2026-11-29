#!/usr/bin/env python3
"""Paired retrieval benchmark: index-time context (contextual retrieval) vs. plain indexes.

Both indexes must hold the same passages in the same order; only the indexed text
differs. Questions, encoder, reranker, candidates and hops are identical across
configurations. Retrieval only: no LLM calls.

.venv/bin/python scripts/compare_contextual.py --base <plain index> --ctx <context index> \\
    --n 200 --offset 5050 --range-size 200 --seed 20261023 --dataset-limit 5250 --out <dir>
"""

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np

from rag.config import EncoderConfig, selected_reranker
from rag.data import _iter_rows
from rag.encoder import encode, load_encoder, load_tokenizer
from rag.index import VectorIndex
from rag.rerank import Reranker
from rag.retrieval import Retriever

CUTOFFS = (2, 5, 10, 20)
# (name, index, BM25 on?, compared against)
CONFIGS = (
    ("dense_base", "base", False, None),
    ("hybrid_base", "base", True, None),
    ("dense_ctx", "ctx", False, "dense_base"),
    ("hybrid_ctx", "ctx", True, "hybrid_base"),
    ("hybrid_ctx_bm25_only", "mixed", True, "hybrid_base"),
)


def both(record, k):
    return set(record["gold_titles"]) <= set(record["hits"][:k])


def bootstrap(delta, seed):
    means = np.random.default_rng(seed).choice(delta, (10000, len(delta))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--ctx", type=Path, required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--offset", type=int, default=5050)
    p.add_argument("--range-size", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261023)
    p.add_argument("--dataset-limit", type=int, default=5250)
    p.add_argument("--cost-sample", type=int, default=500)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = list(_iter_rows("validation", args.dataset_limit))[
        args.offset : args.offset + args.range_size
    ]
    rows = random.Random(args.seed).sample(rows, args.n)
    questions = [
        (r["id"], r["question"], list(dict.fromkeys(r["supporting_facts"]["title"]))) for r in rows
    ]

    base, ctx = VectorIndex.load(args.base), VectorIndex.load(args.ctx)
    if [x.title for x in base.passages] != [x.title for x in ctx.passages]:
        raise SystemExit("indexes must hold the same passages in the same order")
    if base.fingerprint != ctx.fingerprint:
        raise SystemExit("indexes were built with different encoders")
    if any(x.context for x in base.passages):
        raise SystemExit("--base must be a plain index")
    titles = {x.title for x in base.passages}
    if any(not set(g) <= titles for _, _, g in questions):
        raise SystemExit("corpus lacks gold paragraphs")
    # Dense vectors of the plain index with the enriched BM25 text: isolates BM25.
    mixed = VectorIndex(base.index, ctx.passages, base.fingerprint, base.metadata)
    indexes = {"base": base, "ctx": ctx, "mixed": mixed}

    config = EncoderConfig(max_length=512)
    tokenizer, encoder = load_tokenizer(config), load_encoder(config)
    reranker = Reranker(selected_reranker())
    retrievers, bm25_seconds = {}, {}
    for name, which, use_bm25, _ in CONFIGS:
        started = time.perf_counter()
        retrievers[name] = Retriever(
            indexes[which], encoder, tokenizer, config,
            reranker=reranker, candidates=50, hops=2, use_bm25=use_bm25, rrf_k=60,
        )  # fmt: skip
        if use_bm25:
            bm25_seconds[name] = time.perf_counter() - started
        retrievers[name].retrieve("warm-up question", 20)

    records = []
    names = [c[0] for c in CONFIGS]
    for i, (qid, question, gold) in enumerate(questions):
        for name in names[i % len(names) :] + names[: i % len(names)]:  # rotate for timing
            started = time.perf_counter()
            result = retrievers[name].retrieve(question, 20)
            records.append(
                {
                    "id": qid,
                    "config": name,
                    "question": question,
                    "gold_titles": gold,
                    "hits": [h.passage.title for h in result.hits],
                    "first_hop": [h.passage.title for h in result.first_hop],
                    "candidates": [h.passage.title for h in result.candidates],
                    "seconds": time.perf_counter() - started,
                }
            )
        print(f"{i + 1}/{len(questions)}", flush=True)
    with (args.out / "records.jsonl").open("w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)

    by = {(r["id"], r["config"]): r for r in records}
    metrics = {}
    for name in names:
        rows_ = [r for r in records if r["config"] == name]
        secs = [r["seconds"] for r in rows_]
        metrics[name] = {
            "n": len(rows_),
            "both_gold": {str(k): statistics.mean(both(r, k) for r in rows_) for k in CUTOFFS},
            "gold_recall@5": statistics.mean(
                len(set(r["gold_titles"]) & set(r["hits"][:5])) / len(r["gold_titles"])
                for r in rows_
            ),
            "both_gold_in_first_hop_top50": statistics.mean(
                set(r["gold_titles"]) <= set(r["first_hop"]) for r in rows_
            ),
            "both_gold_in_candidates": statistics.mean(
                set(r["gold_titles"]) <= set(r["candidates"]) for r in rows_
            ),
            "mean_seconds": statistics.mean(secs),
            "median_seconds": statistics.median(secs),
            "p90_seconds": float(np.quantile(secs, 0.9)),
        }
    paired = {}
    for name, _, _, against in CONFIGS:
        if not against:
            continue
        paired[f"{name}_vs_{against}"] = {}
        for k in CUTOFFS:
            delta = np.array(
                [
                    int(both(by[(q, name)], k)) - int(both(by[(q, against)], k))
                    for q, _, _ in questions
                ]
            )
            paired[f"{name}_vs_{against}"][str(k)] = {
                "wins": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
                "delta": float(delta.mean()),
                "delta_95pct_bootstrap": bootstrap(delta, args.seed + k),
            }

    # Indexing cost: embed one random sample both ways on this machine.
    ids = np.random.default_rng(args.seed).choice(len(base), args.cost_sample, replace=False)
    cost = {}
    for label, texts in (
        ("base", [base.passages[i].to_index_text() for i in ids]),
        ("ctx", [ctx.passages[i].to_index_text() for i in ids]),
    ):
        started = time.perf_counter()
        encode(encoder, texts, tokenizer, config)
        cost[f"{label}_passages_per_second"] = len(texts) / (time.perf_counter() - started)
    lengths = {
        label: [
            len(ids_)
            for ids_ in tokenizer(
                config.prepare([x.to_index_text() for x in idx.passages], "passage")
            )["input_ids"]
        ]
        for label, idx in (("base", base), ("ctx", ctx))
    }
    gold_titles = {t for _, _, g in questions for t in g}
    context_of = {x.title: x.context for x in ctx.passages}
    cost.update(
        {
            "corpus_passages": len(base),
            "enriched_passages": sum(bool(x.context) for x in ctx.passages),
            "enriched_gold_passages": f"{sum(bool(context_of[t]) for t in gold_titles)}/{len(gold_titles)}",
            "mean_tokens": {k: statistics.mean(v) for k, v in lengths.items()},
            "over_512_tokens": {k: sum(n > 512 for n in v) for k, v in lengths.items()},
            "context_build_seconds": ctx.metadata.get("context_seconds"),
            "ctx_full_embedding_seconds": ctx.metadata.get("embedding_seconds"),
            "bm25_build_seconds": bm25_seconds,
            "passages_json_bytes": {
                "base": (args.base / "passages.json").stat().st_size,
                "ctx": (args.ctx / "passages.json").stat().st_size,
            },
        }
    )
    summary = {
        "settings": {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "ids": [q for q, _, _ in questions],
            "encoder": base.fingerprint,
            "reranker": selected_reranker(),
            "reranker_sha256": sha256(Path(selected_reranker()) / "model.safetensors"),
            "base_passages_sha256": sha256(args.base / "passages.json"),
            "ctx_passages_sha256": sha256(args.ctx / "passages.json"),
            "context_version": ctx.metadata.get("context"),
            "device": str(config.device),
            "candidates": 50,
            "hops": 2,
            "rrf_k": 60,
        },
        "metrics": metrics,
        "paired": paired,
        "indexing_cost": cost,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({"metrics": metrics, "paired": paired, "indexing_cost": cost}, indent=1))


if __name__ == "__main__":
    main()
