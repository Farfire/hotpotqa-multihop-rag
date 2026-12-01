#!/usr/bin/env python3
"""Paired retrieval benchmark: plain vs. index-time-context indexes, stage by stage.

All indexes must hold the same passages in the same order; only the indexed text
differs. Questions, encoder, reranker, candidates and hops are identical across
configurations. Query rewriting, when requested, replays an existing Gemini
cache and never calls the API: a cache miss is recorded and falls back to hybrid.

.venv/bin/python scripts/compare_contextual.py --base <plain index> \\
    --ctx inbound=<index> --ctx situated=<index> [--rewrite-cache <dir>] \\
    --n 200 --offset 5050 --range-size 200 --seed 20261023 --dataset-limit 5250 --out <dir>
"""

import argparse
import hashlib
import html
import json
import random
import re
import statistics
import time
import urllib.parse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rag.architectures.query_rewrite import retrieve_query_rewrite
from rag.architectures.rewrite import PROMPT_V1, GeminiQueryRewriter
from rag.config import EncoderConfig, selected_reranker
from rag.context import support
from rag.data import _iter_rows
from rag.encoder import encode, load_encoder, load_tokenizer
from rag.generate import MODEL
from rag.index import VectorIndex
from rag.rerank import Reranker
from rag.retrieval import Retriever

CUTOFFS = (2, 5, 10, 20)
# Stage metrics, in pipeline order: did both gold paragraphs survive this stage?
STAGES = (
    "dense_top50",  # E5 first-stage candidates
    "bm25_top50",  # BM25 first-stage candidates (hybrid only)
    "candidates_top50",  # fused (or dense) pool handed to the reranker
    "rerank_top2",  # cross-encoder order before the second hop
    "rerank_top5",
    "expanded_pool",  # after second-hop expansion, before final ordering
    *(f"final_top{k}" for k in CUTOFFS),
)


class CacheMiss(Exception):
    pass


class CachedRewriter(GeminiQueryRewriter):
    """Replays the published run's rewrite cache; never builds a client."""

    def __init__(self, cache_dir: Path):
        self.model, self.cache_dir, self.prompt = MODEL, cache_dir, PROMPT_V1
        self.types = SimpleNamespace(
            GenerateContentConfig=lambda **_: None, AutomaticFunctionCallingConfig=lambda **_: None
        )

    def request(self, **_):
        raise CacheMiss


def covers(gold, titles):
    return bool(titles) and set(gold) <= set(titles)


def stage_flags(gold, result):
    titles = lambda hits: [h.passage.title for h in hits]  # noqa: E731
    flags = {
        "dense_top50": covers(gold, titles(result.dense_hits)),
        "bm25_top50": covers(gold, titles(result.bm25_hits)) if result.bm25_hits else None,
        "candidates_top50": covers(gold, titles(result.initial_candidates)),
        "rerank_top2": covers(gold, titles(result.first_hop[:2])),
        "rerank_top5": covers(gold, titles(result.first_hop[:5])),
        "expanded_pool": covers(gold, titles(result.candidates)),
    }
    flags.update({f"final_top{k}": covers(gold, titles(result.hits[:k])) for k in CUTOFFS})
    return flags


def bootstrap(delta, seed):
    means = np.random.default_rng(seed).choice(delta, (10000, len(delta))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(text):
    return " ".join(re.findall(r"\w+", html.unescape(text).casefold()))


def summarize(records, configs, ids, seed):
    by = {(r["id"], r["config"]): r for r in records}
    metrics, paired = {}, {}
    for name, *_ in configs:
        rows = [by[(q, name)] for q in ids]
        secs = [r["seconds"] for r in rows]
        metrics[name] = {
            "n": len(rows),
            **{
                s: statistics.mean(r["stages"][s] for r in rows)
                for s in STAGES
                if rows[0]["stages"][s] is not None
            },
            "mean_seconds": statistics.mean(secs),
            "p90_seconds": float(np.quantile(secs, 0.9)),
        }
        statuses = [r["rewrite_status"] for r in rows if r.get("rewrite_status")]
        if statuses:
            metrics[name]["rewrite_status"] = {s: statuses.count(s) for s in set(statuses)}
    for name, _, _, _, against, *_ in configs:
        if not against:
            continue
        paired[f"{name}_vs_{against}"] = {}
        for i, s in enumerate(STAGES):
            if (
                by[(ids[0], name)]["stages"][s] is None
                or by[(ids[0], against)]["stages"][s] is None
            ):
                continue
            delta = np.array(
                [int(by[(q, name)]["stages"][s]) - int(by[(q, against)]["stages"][s]) for q in ids]
            )
            paired[f"{name}_vs_{against}"][s] = {
                "wins": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
                "delta": float(delta.mean()),
                "delta_95pct_bootstrap": bootstrap(delta, seed + i),
            }
    return {"metrics": metrics, "paired": paired}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--ctx", action="append", required=True, help="name=path, repeatable")
    p.add_argument("--rewrite-cache", type=Path, default=None)
    p.add_argument("--articles", type=Path, default=None, help="situated-cache/articles for audits")
    p.add_argument("--subset", action="append", default=[], help="name=start:end dataset rows")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--offset", type=int, default=5050)
    p.add_argument("--range-size", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261023)
    p.add_argument("--dataset-limit", type=int, default=5250)
    p.add_argument("--cost-sample", type=int, default=500)
    p.add_argument(
        "--one-hop", action="store_true", help="also run dense/hybrid (± each context) with hops=1"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = list(enumerate(_iter_rows("validation", args.dataset_limit)))[
        args.offset : args.offset + args.range_size
    ]
    rows = random.Random(args.seed).sample(rows, args.n)
    questions = [
        (
            i,
            r["id"],
            r["question"],
            r["answer"],
            list(dict.fromkeys(r["supporting_facts"]["title"])),
        )
        for i, r in rows
    ]

    base = VectorIndex.load(args.base)
    contexts = {
        name: VectorIndex.load(Path(path)) for name, path in (c.split("=", 1) for c in args.ctx)
    }
    for name, index in contexts.items():
        if [x.title for x in index.passages] != [x.title for x in base.passages]:
            raise SystemExit(f"{name}: indexes must hold the same passages in the same order")
        if index.fingerprint != base.fingerprint:
            raise SystemExit(f"{name}: indexes were built with different encoders")
    if any(x.context for x in base.passages):
        raise SystemExit("--base must be a plain index")
    titles = {x.title for x in base.passages}
    if any(not set(q[4]) <= titles for q in questions):
        raise SystemExit("corpus lacks gold paragraphs")

    # (name, index, BM25?, rewrite?, compared against[, hops])
    configs = [("dense_base", base, False, False, None), ("hybrid_base", base, True, False, None)]
    if args.one_hop:
        configs += [
            ("dense_base_1hop", base, False, False, "dense_base", 1),
            ("hybrid_base_1hop", base, True, False, "hybrid_base", 1),
        ]
    for name, index in contexts.items():
        # Plain dense vectors with enriched BM25 text isolates the BM25 effect.
        mixed = VectorIndex(base.index, index.passages, base.fingerprint, base.metadata)
        configs += [
            (f"dense_{name}", index, False, False, "dense_base"),
            (f"hybrid_{name}", index, True, False, "hybrid_base"),
            (f"hybrid_{name}_bm25_only", mixed, True, False, "hybrid_base"),
        ]
        if args.one_hop:
            configs += [
                (f"dense_{name}_1hop", index, False, False, "dense_base_1hop", 1),
                (f"hybrid_{name}_1hop", index, True, False, "hybrid_base_1hop", 1),
            ]
    if args.rewrite_cache:
        configs.append(("query_rewrite_base", base, True, True, "hybrid_base"))
        configs += [
            (f"query_rewrite_{n}", contexts[n], True, True, "query_rewrite_base") for n in contexts
        ]

    config = EncoderConfig(max_length=512)
    tokenizer, encoder = load_tokenizer(config), load_encoder(config)
    reranker = Reranker(selected_reranker())
    rewriter = CachedRewriter(args.rewrite_cache) if args.rewrite_cache else None
    engines, bm25_seconds = {}, {}
    hops_of = {c[0]: (c[5] if len(c) > 5 else 2) for c in configs}
    for name, index, use_bm25, *_ in configs:
        key = (id(index), use_bm25, hops_of[name])
        if key not in engines:
            started = time.perf_counter()
            engines[key] = Retriever(
                index, encoder, tokenizer, config,
                reranker=reranker, candidates=50, hops=key[2], use_bm25=use_bm25, rrf_k=60,
            )  # fmt: skip
            if use_bm25:
                bm25_seconds[name] = time.perf_counter() - started
            engines[key].retrieve("warm-up question", 20)

    records = []
    sink = (args.out / "records.jsonl").open("w")  # written as we go: interruptions keep work
    names = [c[0] for c in configs]
    spec = {c[0]: c for c in configs}
    for i, (row, qid, question, answer, gold) in enumerate(questions):
        for name in names[i % len(names) :] + names[: i % len(names)]:  # rotate for timing
            _, index, use_bm25, rewrite, *_ = spec[name]
            engine = engines[(id(index), use_bm25, hops_of[name])]
            started = time.perf_counter()
            if rewrite:
                result = retrieve_query_rewrite(engine, rewriter, question, 20)
            else:
                result = engine.retrieve(question, 20)
            seconds = time.perf_counter() - started
            trace = getattr(result, "trace", {})
            records.append(
                {
                    "row": row,
                    "id": qid,
                    "config": name,
                    "question": question,
                    "answer": answer,
                    "gold_titles": gold,
                    "hits": [h.passage.title for h in result.hits],
                    "first_hop": [h.passage.title for h in result.first_hop[:5]],
                    "stages": stage_flags(gold, result),
                    "seconds": seconds,
                    "rewrite_status": (
                        trace.get("error_type") or trace.get("status") if rewrite else None
                    ),
                }
            )
            sink.write(json.dumps(records[-1], ensure_ascii=False) + "\n")
        if (i + 1) % 50 == 0:
            sink.flush()
            print(f"{i + 1}/{len(questions)}", flush=True)
    sink.close()

    ids = [q[1] for q in questions]
    results = {"all": summarize(records, configs, ids, args.seed)}
    for subset in args.subset:
        label, span = subset.split("=")
        start, end = map(int, span.split(":"))
        chosen = [q[1] for q in questions if start <= q[0] < end]
        if chosen:
            results[label] = {"n": len(chosen), **summarize(records, configs, chosen, args.seed)}

    # Indexing cost and audits, per context index.
    sample = np.random.default_rng(args.seed).choice(
        len(base), min(args.cost_sample, len(base)), replace=False
    )

    def throughput(index):
        texts = [index.passages[i].to_index_text() for i in sample]
        started = time.perf_counter()
        encode(encoder, texts, tokenizer, config)
        return len(texts) / (time.perf_counter() - started)

    def lengths(index):
        ids_ = tokenizer(config.prepare([x.to_index_text() for x in index.passages], "passage"))
        return [len(x) for x in ids_["input_ids"]]

    base_lengths = lengths(base)
    cost = {
        "base": {
            "passages_per_second": throughput(base),
            "mean_tokens": statistics.mean(base_lengths),
            "over_512_tokens": sum(n > 512 for n in base_lengths),
            "passages_json_bytes": (args.base / "passages.json").stat().st_size,
        }
    }
    gold_titles = {t for q in questions for t in q[4]}
    article_text = {}
    if args.articles:
        for title in titles:
            path = args.articles / (urllib.parse.quote(title, safe="")[:200] + ".json")
            if path.exists():
                article_text[title] = json.loads(path.read_text())["text"]
    audit = {}
    for (name, path), index in zip((c.split("=", 1) for c in args.ctx), contexts.values()):
        token_lengths = lengths(index)
        context_of = {x.title: x.context for x in index.passages}
        text_of = {x.title: x.to_document() for x in index.passages}
        cost[name] = {
            "passages_per_second": throughput(index),
            "mean_tokens": statistics.mean(token_lengths),
            "over_512_tokens": sum(n > 512 for n in token_lengths),
            "passages_json_bytes": (Path(path) / "passages.json").stat().st_size,
            "context_seconds": index.metadata.get("context_seconds"),
            "embedding_seconds": index.metadata.get("embedding_seconds"),
            "reused_embeddings": index.metadata.get("reused_embeddings"),
        }
        # Answer injection: the gold answer appears in a gold passage's context but
        # not in its own text. Context is question-independent, so this is not label
        # leakage; when the answer is also absent from the source article, the
        # generator supplied it from its own knowledge.
        injected, unsupported = 0, 0
        for _, _, _, answer, gold in questions:
            norm = normalize(answer)
            if norm in {"yes", "no"} or len(norm) < 3:
                continue
            hits = [
                t
                for t in gold
                if norm in normalize(context_of[t]) and norm not in normalize(text_of[t])
            ]
            injected += bool(hits)
            unsupported += any(
                t in article_text and norm not in normalize(article_text[t]) for t in hits
            )
        supports = [
            support(context_of[t], article_text[t])
            for t in titles
            if context_of[t] and t in article_text
        ]
        audit[name] = {
            "enriched_passages": sum(bool(c) for c in context_of.values()),
            "enriched_gold_passages": f"{sum(bool(context_of[t]) for t in gold_titles)}/{len(gold_titles)}",
            "questions_with_answer_injected_into_gold_context": injected,
            "of_which_answer_absent_from_source_article": unsupported if article_text else None,
            "mean_entity_support": statistics.mean(supports) if supports else None,
            "contexts_with_support_below_0.8": sum(s < 0.8 for s in supports) if supports else None,
        }
    cost["bm25_build_seconds"] = bm25_seconds

    summary = {
        "settings": {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "ids": ids,
            "corpus_size": len(base),
            "encoder": base.fingerprint,
            "reranker": selected_reranker(),
            "reranker_sha256": sha256(Path(selected_reranker()) / "model.safetensors"),
            "base_passages_sha256": sha256(args.base / "passages.json"),
            "context_versions": {n: i.metadata.get("context") for n, i in contexts.items()},
            "rewrite_model": MODEL if args.rewrite_cache else None,
            "device": str(config.device),
            "candidates": 50,
            "hops": {name: hops_of[name] for name in names},
            "rrf_k": 60,
        },
        "results": results,
        "indexing_cost": cost,
        "audit": audit,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({"all": results["all"]["metrics"], "audit": audit}, indent=1))


if __name__ == "__main__":
    main()
