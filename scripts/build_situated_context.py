#!/usr/bin/env python3
"""Anthropic-style contextual retrieval: situate each passage in its full source article.

For every corpus passage (a Wikipedia lead paragraph) this fetches the article
as it stood on 2017-10-01 (HotpotQA's Wikipedia dump date) and asks a local LLM
for a short context. The model sees only the article and the passage: never a
question, answer or supporting fact. Free and local; responses are cached.

pip install mlx-lm mwparserfromhell certifi   # Apple silicon
.venv/bin/python scripts/build_situated_context.py --index artifacts/sample-base \\
    --out artifacts/sample-situated.json
"""

import argparse
import html
import json
import ssl
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import certifi
import mwparserfromhell

from rag.context import SITUATE_PROMPT, support
from rag.index import VectorIndex

API = "https://en.wikipedia.org/w/api.php"
SNAPSHOT = "2017-10-01T00:00:00Z"
USER_AGENT = "hotpotqa-contextual-research/0.1 (offline retrieval benchmark)"
# python.org macOS builds ship without CA roots, so use certifi's bundle.
TLS = ssl.create_default_context(cafile=certifi.where())


def fetch_article(title: str, redirects_left: int = 2) -> dict:
    """Plain text of the last revision before SNAPSHOT, following redirects."""
    query = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "redirects": 1,
            "prop": "revisions",
            "rvprop": "timestamp|content",
            "rvslots": "main",
            "rvlimit": 1,
            "rvdir": "older",
            "rvstart": SNAPSHOT,
            "titles": title,
        }
    )
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": USER_AGENT})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=30, context=TLS) as response:
                page = json.load(response)["query"]["pages"][0]
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or attempt == 5:
                raise
            time.sleep(float(exc.headers.get("Retry-After") or 0) or 5 * 2**attempt)
    revision = (page.get("revisions") or [None])[0]
    wikitext = (revision or {}).get("slots", {}).get("main", {}).get("content")
    if wikitext is None:  # no 2017 revision, or its content was later suppressed
        return {"title": page.get("title"), "timestamp": None, "text": ""}
    if wikitext.lstrip().upper().startswith("#REDIRECT"):
        # A 2017 redirect: follow its target once at the same snapshot.
        target = mwparserfromhell.parse(wikitext).filter_wikilinks()
        if not target or redirects_left == 0:  # dangling redirect or redirect loop
            return {"title": title, "timestamp": None, "text": ""}
        return fetch_article(str(target[0].title), redirects_left - 1)
    return {
        "title": page["title"],
        "timestamp": revision["timestamp"],
        "text": mwparserfromhell.parse(wikitext).strip_code().strip(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--index", type=Path, required=True, help="plain index whose passages to situate"
    )
    p.add_argument("--out", type=Path, required=True, help="JSON {title: context}")
    p.add_argument("--cache", type=Path, default=Path("artifacts/situated-cache"))
    p.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    p.add_argument("--document-chars", type=int, default=6000)
    p.add_argument("--max-tokens", type=int, default=100)
    p.add_argument("--fetch-only", action="store_true", help="cache articles; no generation")
    args = p.parse_args()

    passages = VectorIndex.load(args.index).passages
    articles_dir, contexts_dir = args.cache / "articles", args.cache / "contexts" / args.model
    articles_dir.mkdir(parents=True, exist_ok=True)
    contexts_dir.mkdir(parents=True, exist_ok=True)
    if not args.fetch_only:
        from mlx_lm import generate, load  # optional dependency

        model, tokenizer = load(args.model)

    contexts, rows, fetch_seconds, generate_seconds = {}, [], 0.0, 0.0
    for i, passage in enumerate(passages, 1):
        key = urllib.parse.quote(passage.title, safe="")[:200]
        article_path = articles_dir / f"{key}.json"
        if not article_path.exists():
            started = time.perf_counter()
            article_path.write_text(json.dumps(fetch_article(html.unescape(passage.title))))
            fetch_seconds += time.perf_counter() - started
        article = json.loads(article_path.read_text())
        document = article["text"][: args.document_chars]
        context_path = contexts_dir / f"{key}.json"
        if args.fetch_only:
            continue
        if not document:
            row = {"title": passage.title, "context": "", "missing_article": True}
        elif context_path.exists():
            row = json.loads(context_path.read_text())
            row["support"] = support(row["context"], article["text"])
        else:
            prompt = tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": SITUATE_PROMPT.format(
                            document=document, chunk=passage.to_document()
                        ),
                    }
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            started = time.perf_counter()
            context = generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens)
            seconds = time.perf_counter() - started
            generate_seconds += seconds
            row = {
                "title": passage.title,
                "context": context.strip(),
                "article_timestamp": article["timestamp"],
                "prompt_tokens": len(tokenizer.encode(prompt)),
                "output_tokens": len(tokenizer.encode(context)),
                "seconds": seconds,
                "support": support(context, article["text"]),
            }
            context_path.write_text(json.dumps(row, ensure_ascii=False))
        contexts[passage.title] = row["context"]
        rows.append(row)
        if i % 25 == 0:
            print(f"{i}/{len(passages)}", flush=True)

    if args.fetch_only:
        print(f"fetched {len(passages)} articles in {fetch_seconds:.0f}s")
        return
    args.out.write_text(json.dumps(contexts, ensure_ascii=False, indent=0))
    generated = [r for r in rows if r.get("context")]
    stats = {
        "model": args.model,
        "snapshot": SNAPSHOT,
        "document_chars": args.document_chars,
        "passages": len(rows),
        "with_context": len(generated),
        "missing_article": sum(bool(r.get("missing_article")) for r in rows),
        "fetch_seconds_this_run": fetch_seconds,
        "generate_seconds_this_run": generate_seconds,
        "mean_seconds_per_passage": statistics.mean(r["seconds"] for r in generated),
        "prompt_tokens": sum(r["prompt_tokens"] for r in generated),
        "output_tokens": sum(r["output_tokens"] for r in generated),
        "mean_support": statistics.mean(r["support"] for r in generated),
        "support_below_0.8": sum(r["support"] < 0.8 for r in generated),
    }
    args.out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
