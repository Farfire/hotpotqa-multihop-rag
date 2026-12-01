# Contextual retrieval (index-time document context)

> **Superseded by [final-evaluation.md](final-evaluation.md).** The larger, held-out evaluation confirms the stage-level inbound-context gains but finds no final top-5 effect. The situated-context top-2 gain reported below did **not** replicate on 200 fresh questions.

Two variants are reported: **inbound-mention context** on the full 48k benchmark corpus, and **situated context from the full source article** (Anthropic's method, local LLM) on a controlled 100-question sample, [below](#situated-context-from-the-full-source-article-anthropics-method-controlled-sample).

## Headline

Adding corpus-derived context to each passage before indexing **raised top-2 retrieval** (dense: both gold paragraphs in the top 2 for 63.5% vs 60.0% of questions, paired 95% bootstrap interval +1.0 to +6.5 points) and **first-hop coverage** (both gold paragraphs among the 50 first-hop candidates: 90.5% vs 84.5% dense, 92.5% vs 83.5% hybrid). It did **not** change top-5 retrieval (89.5–90.0% everywhere), because the existing second hop already recovers most of the same passages. Query latency is unchanged; indexing costs about 15% more tokens.

These are retrieval metrics on one 200-question slice, not answer accuracy.

## What existed before, and what is new

| Capability | Before this change | Where |
|---|---|---|
| BM25 | Yes, inverted-index BM25Okapi over title + paragraph | `src/rag/sparse.py` |
| Hybrid search | Yes, E5 + BM25 with reciprocal-rank fusion (k=60) | `src/rag/sparse.py`, `retrieval.py` |
| Reranking | Yes, fine-tuned MiniLM cross-encoder over 50 candidates | `src/rag/rerank.py` |
| Second hop | Yes, exact title mentions in the top-2 anchors, else a dense/hybrid query with "Known context: <anchor>" | `src/rag/retrieval.py` |
| Query rewriting | Yes, Gemini follow-up queries grounded in retrieved evidence | `src/rag/architectures/` |
| **Document-context enrichment before indexing** | **No.** Only the title was prepended (`Passage.to_document`) | new: `src/rag/context.py` |

The difference from query rewriting: the second hop's "Known context" and Gemini rewriting change the **query** at search time, once per question. Contextual retrieval changes the **indexed document** once, offline, so every later query sees the enriched text in both the E5 embedding and the BM25 index. The retired sibling repository `hotpotqa-rag` (including its `wip/unsaved-local-work` branch) had the same components and also no index-time enrichment; its "contextual" training pairs are query-side. It is preserved as a git bundle plus artifacts in the local `hotpotqa-rag-archive` folder.

## Method

Anthropic's [contextual retrieval](https://www.anthropic.com/news/contextual-retrieval) prepends an LLM-written explanation of where a chunk sits in its parent document. HotpotQA passages are already complete Wikipedia introduction paragraphs, so there is no parent document to summarise. The missing context is how **other** articles describe the passage. For each passage, `inbound_contexts` appends up to 3 sentences (≤300 characters each) from other corpus passages that mention its title exactly:

```
Jane Austen. An English novelist.
Mentioned in: Emma: Emma is a comic novel by Jane Austen. | Pride and Prejudice: It was written by Jane Austen in 1813.
```

- **Index only.** The context goes into the E5 embedding and BM25 (`Passage.to_index_text`). The cross-encoder, the second-hop query and the passage shown to the user still use the original `title. text`.
- **Appended, not prepended.** E5 truncates at 512 tokens, so the context goes after the paragraph. Truncation can cut the context but never the original text.
- **No LLM and no API calls.** It runs deterministically in 15 seconds for 48,466 passages.

### No gold-label leakage

The context reads only passage titles and texts. It never sees questions, answers, supporting facts or corpus order. The corpus is pooled from question rows, so corpus order groups each question's 10 paragraphs; to keep that grouping out of the context, sources are chosen **alphabetically**. Tests cover both points (`tests/test_context.py`): the context is unchanged when the corpus is shuffled, and question/answer text never appears in it.

## Setup (controlled)

- Questions: the same 200 validation rows `[5050, 5250)`, seed `20261023`, as the published benchmark.
- Corpus: the published 48,466-paragraph benchmark index, reused unchanged as the baseline (passages.json sha256 `d526155b8448…` in `contextual-retrieval.json`; preserved in `hotpotqa-rag-archive/artifacts/three-architectures-200-20261023/index`). The contextual index re-embeds the **same passages in the same order** (`build_index.py --passages-from … --context inbound`).
- Shared settings: `intfloat/e5-base-v2` (512 tokens), the bundled `models/reranker-hardneg` (same checksum as the published run), 50 candidates, 2 hops, RRF k=60, Apple M1 Pro (MPS). Configuration order rotates per question.
- `hybrid_ctx_bm25_only` uses the plain dense vectors with the enriched BM25 text, which isolates the BM25 effect.

## Results

| Configuration | Both gold @2 | @5 | @10 | @20 | Gold recall @5 | Both in first-hop top 50 | Both in candidates | Mean / p90 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense (baseline) | 60.0% | 89.5% | 92.0% | 94.5% | 94.3% | 84.5% | 95.5% | 0.281 / 0.380 |
| hybrid (baseline) | 59.0% | 90.0% | 94.0% | 96.0% | 94.8% | 83.5% | 96.0% | 0.298 / 0.424 |
| dense + context | **63.5%** | 89.5% | 92.5% | 95.5% | 94.5% | **90.5%** | 96.5% | 0.280 / 0.379 |
| hybrid + context | 61.5% | 89.5% | 94.5% | 96.0% | 94.5% | **92.5%** | **97.5%** | 0.296 / 0.405 |
| hybrid + context in BM25 only | 62.0% | 90.0% | 94.5% | 96.0% | 95.0% | **93.0%** | 96.5% | 0.296 / 0.409 |

The baselines reproduce the published benchmark exactly (dense 89.5%, hybrid 90.0% at @5), so the existing index and code are reproducible.

### Paired differences against the matching baseline (200 questions)

| Comparison | Cutoff | Wins | Losses | Delta | 95% bootstrap interval |
|---|---:|---:|---:|---:|---:|
| dense + context vs dense | @2 | 8 | 1 | +3.5 pts | +1.0 to +6.5 |
| | @5 | 1 | 1 | 0.0 | −1.5 to +1.5 |
| | @10 | 1 | 0 | +0.5 | 0.0 to +1.5 |
| | @20 | 2 | 0 | +1.0 | 0.0 to +2.5 |
| hybrid + context vs hybrid | @2 | 7 | 2 | +2.5 | −0.5 to +5.5 |
| | @5 | 0 | 1 | −0.5 | −1.5 to 0.0 |
| | @10 | 2 | 1 | +0.5 | −1.0 to +2.5 |
| | @20 | 0 | 0 | 0.0 | 0.0 to 0.0 |
| hybrid + context in BM25 only vs hybrid | @2 | 7 | 1 | +3.0 | +0.5 to +6.0 |
| | @5 | 0 | 0 | 0.0 | 0.0 to 0.0 |
| | @10 | 1 | 0 | +0.5 | 0.0 to +1.5 |

The single top-5 loss is "FC Barcelona ambassador Ronaldinho won what French award…" (gold: *2004–05 FC Barcelona season*, *Ronaldinho*). "Ronaldinho" is a hub title: many passages mention it, so its context comes from alphabetically first, unrelated passages.

## Indexing cost

| | Plain | Context |
|---|---:|---:|
| Passages enriched | – | 10,577 / 48,466 (21.8%); 219 / 398 gold paragraphs |
| Mean E5 tokens per passage | 126.7 | 145.2 (+14.6%) |
| Passages over 512 tokens (truncated) | 76 | 86 |
| Context generation | – | 15.2 s (CPU, no API) |
| E5 throughput, same 500-passage sample, MPS | 65.8 /s | 57.7 /s (−12%) |
| Full corpus embedding | ≈ 12.3 min (from throughput) | 13.9 min (measured) |
| BM25 build | 5.2 s | 5.6 s |
| `passages.json` | 28.4 MB | 32.5 MB (+14%) |
| FAISS index | 149 MB | 149 MB (same dimension) |
| Query latency | unchanged (within ±0.02 s) | |

## Interpretation

- The gain is concentrated where the second hop has not yet run. Inbound sentences let a bridge entity's own paragraph match questions phrased in terms of the article that mentions it, so both gold paragraphs enter the first-hop 50 more often (+6 to +9 points). At @5 the second hop, which already follows the same title links at query time, catches those cases anyway.
- In the hybrid pipeline, most of the gain comes from BM25: context in BM25 alone matches or beats context in both indexes.
- Practical value: a better top 2 matters when a generator reads only two or three passages, or when the second hop is disabled to save latency. This run did not measure answer accuracy.

## Limitations

- One 200-question slice. Intervals that touch zero (all @5–@20 deltas, hybrid @2) are inconclusive. Run a larger, disjoint slice before claiming a general effect.
- HotpotQA's bridge questions were built from Wikipedia hyperlinks, so link-derived context is unusually informative here. Expect smaller gains on corpora without that structure.
- The corpus is pooled from validation rows that include the evaluated questions' paragraphs (the same setup as the published benchmark). The context uses corpus text, never labels, but in a real deployment the corpus would be all of Wikipedia, where hub titles have far more inbound mentions.
- Hub titles get arbitrary (alphabetical) context. Ranking sources by relevance would need a principled, leakage-free criterion and was not tried.
- The LLM-generated variant is evaluated separately below, on a sample only.
- Query rewriting was not re-run on the contextual index (it needs Gemini calls).

## Reproduce

```bash
python scripts/build_index.py --passages-from <plain benchmark index> --context inbound --out artifacts/benchmark-index-ctx
python scripts/compare_contextual.py --base <plain benchmark index> --ctx artifacts/benchmark-index-ctx \
  --n 200 --offset 5050 --range-size 200 --seed 20261023 --dataset-limit 5250 --out artifacts/contextual-run
```

Machine-readable values, question IDs and checksums are in [contextual-retrieval.json](contextual-retrieval.json).

# Situated context from the full source article (Anthropic's method), controlled sample

## Headline

Situating each paragraph in its **full 2017 Wikipedia article** with a free local LLM raised top-2 retrieval on a 100-question sample: dense 66% to 73% (paired 95% interval +2 to +13 points), hybrid 70% to 74% (+1 to +8). That is about twice the gain of inbound-mention context on the same sample (+2 points, interval crossing zero). Top-5 was already 98% on this small corpus, so it could not move. Generating contexts for the full 48k corpus with this setup would take about 34 hours locally, so this was run on a sample only.

## Are the source documents available?

- **Not in HotpotQA.** The dataset ships only the lead paragraph of each article (from the `enwiki-20171001` intro dump), so the "surrounding document" must come from Wikipedia itself.
- **Yes, free, from Wikipedia.** `scripts/build_situated_context.py` fetches, for each corpus title, the **last revision before 2017-10-01** through the MediaWiki API, the same snapshot date as HotpotQA. That avoids text added after the dataset was built. Wikitext is converted to plain text with `mwparserfromhell`. Out of 988 sample titles, 958 had a usable 2017 revision; 30 had none or a suppressed revision and got no context.

## Is there a usable provider?

| Provider | Status | Used? |
|---|---|---|
| Local `mlx-community/Qwen2.5-3B-Instruct-4bit` (MLX, Apple silicon) | Free, no data leaves the machine, 2.5 s/passage on an M1 Pro | **Yes** |
| Local Qwen2.5-1.5B (4-bit) | 1.9 s/passage but less faithful (dated Jane Austen's novels to "the late 18th century") | No |
| Gemini (the project's key is in the macOS Keychain) | Billing tier and price not verifiable from here. The project previously hit free-tier quota (266 failed calls), and free-tier pacing (5.5 s/request) would take about 74 h for 48k passages | No |
| Ollama or another local server | Not installed | No |

## Method and leakage control

- Prompt: Anthropic's published contextual-retrieval prompt, verbatim (`SITUATE_PROMPT`), with the article truncated to its first 6,000 characters (about 1,500 tokens) as the document and the passage as the chunk. Greedy decoding, at most 100 output tokens.
- The model sees **only the article and the passage**: never a question, answer, supporting fact or other passage. Generation is question-independent and cached per title.
- Indexing is the same as before: the context is appended to the E5 and BM25 text only. The reranker and the second hop are unchanged.
- **Faithfulness check:** `support()` is the share of a context's entity-like tokens (capitalised words, numbers) that appear in the source article. Mean support was **0.976**. 25 of 958 contexts (2.6%) scored below 0.8. Manual checks found these are mostly real hallucinations: for example, "2000 Australian Open – Men's Singles" mentions Kafelnikov, who is not in its article text. A hallucination puts the model's own knowledge into the index (not label leakage, but unfaithful context).

## Setup (controlled)

- Questions and corpus: validation rows `[5050, 5150)`. 100 questions; the corpus is their pooled 988 paragraphs. Seed `20261129`.
- Three indexes over the **same passages in the same order**: plain, inbound-mention context, and situated context. Same E5 encoder, bundled reranker, 50 candidates, 2 hops and RRF k=60. Apple M1 Pro (MPS).
- Caveat: a 988-paragraph corpus is much easier than the 48k benchmark corpus (top-5 is 98% for every configuration), so only top-2 can discriminate.

## Results (100 questions)

| Configuration | Both gold @2 | @5 | @10 | First-hop top 50 | Mean / p90 s |
|---|---:|---:|---:|---:|---:|
| dense (plain) | 66% | 98% | 100% | 98% | 0.33 / 0.43 |
| dense + inbound context | 68% | 98% | 100% | 100% | 0.33 / 0.42 |
| dense + situated context | **73%** | 98% | 100% | 97% | 0.33 / 0.43 |
| hybrid (plain) | 70% | 98% | 99% | 97% | 0.35 / 0.46 |
| hybrid + inbound context | 72% | 98% | 99% | 99% | 0.35 / 0.46 |
| hybrid + situated context | **74%** | 99% | 100% | 98% | 0.35 / 0.47 |
| hybrid + situated context in BM25 only | 70% | 99% | 100% | 98% | 0.35 / 0.46 |

| Paired comparison (@2) | Wins | Losses | Delta | 95% bootstrap interval |
|---|---:|---:|---:|---:|
| dense + situated vs dense | 8 | 1 | +7 pts | +2 to +13 |
| hybrid + situated vs hybrid | 4 | 0 | +4 | +1 to +8 |
| dense + inbound vs dense | 3 | 1 | +2 | −2 to +6 |
| hybrid + inbound vs hybrid | 4 | 2 | +2 | −3 to +7 |

The situated gain comes from the **embedding**: situated context in BM25 alone changes nothing at @2, the reverse of the inbound-mention result. Example win: for "What is the birthplace of YouTube's 2016 overview featured creator Wengie?", plain dense ranked *Wengie* and *Huawei* top-2. With the generated context ("YouTube Rewind is a video series produced by YouTube…"), *YouTube Rewind* entered the top 2.

## Cost

| | Sample (988 passages) | Extrapolated to the 48,466-passage benchmark corpus |
|---|---:|---:|
| Article fetch (Wikipedia API, rate-limited, with 429 back-off) | ≈ 50 min | ≈ 40 h; use an offline 2017 dump instead |
| LLM generation (local, 2.52 s/passage) | ≈ 40 min | ≈ 34 h |
| LLM tokens | 1.13 M prompt + 46.5 k output | ≈ 57 M prompt + 2.4 M output |
| Mean E5 tokens per passage | 129.5 → 171.5 (+32%) | similar |
| E5 throughput (same 300-passage sample) | 64.9 → 56.0 passages/s (−14%) | ≈ 12 min → 14 min |
| Money | $0 (local) | $0 locally; any API price is unverified |
| Query latency | unchanged | unchanged |

## Limitations

- Small sample: 100 questions and a 988-paragraph corpus. Intervals are wide and the easy corpus saturates top-5. The 48k-corpus effect is untested for situated context.
- A 3B model with a truncated article (first 6,000 characters): late-article facts are never seen, and about 2.6% of contexts contain unsupported entities.
- Article text comes from 2017 wikitext with templates stripped. Infobox and table facts are mostly lost.
- 30 of 988 titles (3%) had no usable 2017 revision.
- Retrieval only; answer accuracy was not measured.

## Concrete next step

To test on the full benchmark corpus without the API bottleneck, read articles from an offline 2017-10-01 Wikipedia dump (free; download size not checked here) and run generation overnight (about 34 h on this Mac, resumable through the cache). Alternatively, contextualise only the passages that appear as baseline top-50 candidates for a separate tuning slice of questions, and evaluate on a disjoint slice. The selection then never sees the evaluation questions.

## Reproduce

```bash
pip install mlx-lm mwparserfromhell certifi
python scripts/build_index.py --n 100 --offset 5050 --out artifacts/sample-base
python scripts/build_index.py --passages-from artifacts/sample-base --context inbound --out artifacts/sample-inbound
python scripts/build_situated_context.py --index artifacts/sample-base --out artifacts/sample-situated.json
python scripts/build_index.py --passages-from artifacts/sample-base --context-file artifacts/sample-situated.json --out artifacts/sample-situated
python scripts/compare_contextual.py --base artifacts/sample-base --ctx artifacts/sample-situated \
  --n 100 --offset 5050 --range-size 100 --seed 20261129 --dataset-limit 5250 --cost-sample 300 --out artifacts/sample-run-situated
```

Machine-readable values are in [situated-context-sample.json](situated-context-sample.json).
