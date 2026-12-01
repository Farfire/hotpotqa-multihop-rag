#!/usr/bin/env python3
"""Embed the HotpotQA corpus and save a FAISS index.

.venv/bin/python scripts/build_index.py
.venv/bin/python scripts/build_index.py --n 500 --checkpoint artifacts/encoder-finetuned.pt
.venv/bin/python scripts/build_index.py --n 200 --context inbound --out artifacts/demo-index-ctx
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from rag.config import CHECKPOINT_PATH, INDEX_DIR, EncoderConfig
from rag.context import CONTEXT_VERSION, inbound_contexts
from rag.data import load_passages
from rag.encoder import encode, load_encoder, load_tokenizer
from rag.index import VectorIndex, encoder_fingerprint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n", type=int, default=200, help="HotpotQA examples to draw the corpus from"
    )
    parser.add_argument("--split", default="validation")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=f"fine-tuned weights to use instead of the pretrained model "
        f"(try {CHECKPOINT_PATH.name} after training)",
    )
    parser.add_argument("--out", type=Path, default=INDEX_DIR)
    parser.add_argument("--model", default=EncoderConfig().model_name)
    parser.add_argument("--max-length", type=int, default=EncoderConfig().max_length)
    parser.add_argument(
        "--context",
        choices=["none", "inbound"],
        default="none",
        help="index-time context: 'inbound' appends sentences of other passages mentioning it",
    )
    parser.add_argument(
        "--passages-from",
        type=Path,
        default=None,
        help="reuse the exact corpus (order included) of an existing index instead of --n rows",
    )
    parser.add_argument("--offset", type=int, default=0, help="first dataset row of the corpus")
    parser.add_argument(
        "--context-file",
        type=Path,
        default=None,
        help="JSON {title: context} from build_situated_context.py (joined after --context)",
    )
    parser.add_argument(
        "--reuse-embeddings",
        type=Path,
        default=None,
        help="copy vectors from an index built with the same encoder when the indexed text matches",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = EncoderConfig(model_name=args.model, max_length=args.max_length)

    print(f"device: {config.device.type}")
    if args.passages_from:
        passages = [
            dataclasses.replace(p, context="")
            for p in VectorIndex.load(args.passages_from).passages
        ]
    else:
        print(f"loading {args.n} examples from {args.split} ...")
        passages = load_passages(split=args.split, limit=args.n, offset=args.offset)
    print(f"corpus: {len(passages)} unique paragraphs")
    context_seconds = 0.0
    if args.context == "inbound":
        started = time.perf_counter()
        contexts = inbound_contexts(passages)
        context_seconds = time.perf_counter() - started
        passages = [dataclasses.replace(p, context=c) for p, c in zip(passages, contexts)]
        enriched = sum(bool(c) for c in contexts)
        print(f"context: {enriched}/{len(passages)} passages enriched in {context_seconds:.1f}s")
    if args.context_file:
        contexts = json.loads(args.context_file.read_text(encoding="utf-8"))
        passages = [
            dataclasses.replace(
                p, context="\n".join(c for c in (p.context, contexts.get(p.title, "")) if c)
            )
            for p in passages
        ]

    tokenizer = load_tokenizer(config)
    encoder = load_encoder(config, checkpoint=args.checkpoint)
    if args.checkpoint:
        print(f"using fine-tuned weights from {args.checkpoint}")

    fingerprint = encoder_fingerprint(config.model_name, args.checkpoint, config.max_length)
    texts = [p.to_index_text() for p in passages]
    embeddings = np.zeros((len(texts), encoder.embedding_dim), dtype=np.float32)
    todo = list(range(len(texts)))
    if args.reuse_embeddings:
        donor = VectorIndex.load(args.reuse_embeddings)
        donor.check_fingerprint(fingerprint)
        rows = {p.to_index_text(): i for i, p in enumerate(donor.passages)}
        todo = []
        for i, text in enumerate(texts):
            if text in rows:
                embeddings[i] = donor.index.reconstruct(rows[text])
            else:
                todo.append(i)
        print(f"reused {len(texts) - len(todo)} vectors from {args.reuse_embeddings}")

    print(f"encoding {len(todo)} passages ...")
    started = time.perf_counter()
    if todo:
        embeddings[todo] = encode(
            encoder, [texts[i] for i in todo], tokenizer, config, progress_every=10
        )
    elapsed = time.perf_counter() - started
    print(f"embeddings: {embeddings.shape} in {elapsed:.1f}s")

    # The fingerprint records which weights produced these vectors, so a later
    # search with different weights fails loudly instead of returning nonsense.
    index = VectorIndex.build(embeddings, passages, fingerprint)
    index.metadata = {
        "model_name": config.model_name,
        "max_length": config.max_length,
        "split": args.split,
        "n": None if args.passages_from else args.n,
        "passages_from": str(args.passages_from) if args.passages_from else None,
        "offset": args.offset,
        "context": str(args.context_file)
        if args.context_file
        else CONTEXT_VERSION
        if args.context == "inbound"
        else "none",
        "context_seconds": context_seconds,
        "embedding_seconds": elapsed,
        "reused_embeddings": len(texts) - len(todo),
        "device": config.device.type,
    }
    index.save(args.out)
    print(f"saved index to {args.out}  (encoder: {fingerprint})")


if __name__ == "__main__":
    main()
