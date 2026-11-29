# Contextual retrieval (index-time document context)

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

The difference from query rewriting: the second hop's "Known context" and Gemini rewriting change the **query** at search time, once per question. Contextual retrieval changes the **indexed document** once, offline, so every later query sees the enriched text in both the E5 embedding and the BM25 index. The sibling repository `Farfire/hotpotqa-rag` (including its `wip/unsaved-local-work` branch) has the same components and also no index-time enrichment; its "contextual" training pairs are query-side.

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
- Corpus: the published 48,466-paragraph benchmark index, reused unchanged as the baseline (passages.json sha256 `d526155b8448…` in `contextual-retrieval.json`). The contextual index re-embeds the **same passages in the same order** (`build_index.py --passages-from … --context inbound`).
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
- The LLM-generated variant (Anthropic's original) was not run. No paid key was available or authorised. Gemini's free tier at this project's 5.5-second pacing would need about 74 hours for 48k passages, and each passage is already a whole document.
- Query rewriting was not re-run on the contextual index (it needs Gemini calls).

## Reproduce

```bash
python scripts/build_index.py --passages-from <plain benchmark index> --context inbound --out artifacts/benchmark-index-ctx
python scripts/compare_contextual.py --base <plain benchmark index> --ctx artifacts/benchmark-index-ctx \
  --n 200 --offset 5050 --range-size 200 --seed 20261023 --dataset-limit 5250 --out artifacts/contextual-run
```

Machine-readable values, question IDs and checksums are in [contextual-retrieval.json](contextual-retrieval.json).
