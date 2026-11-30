# Final evaluation: contextual retrieval vs. baselines, stage by stage

## Headline

- **Query rewriting is still the only method that raises final top-5 retrieval:** +4.0 points over hybrid (95% interval +1.0 to +7.0) on 200 questions, at about 5 s/question of Gemini latency.
- **Inbound-mention context makes earlier stages better, but not the final top 5.** On 1,000 questions, it lifts candidate recall by about 6–8 points and reranked top-5 by about 4 points, and it never moves final top-5 or top-10 (+0.0 / −0.2 points). The second hop already recovers the passages it adds.
- **LLM context from the full article (Anthropic's method) does not replicate on fresh questions:** +0.5 points top-2, interval −1.0 to +2.5. The earlier +7-point gain holds only on the 100 questions it was first measured on.
- **Hallucinated context is rare:** 0 confirmed answer injections and 2.5% of contexts with unsupported entities.

All numbers are retrieval metrics. Answer accuracy was not measured.

## Success criteria and status

| Criterion | Status |
|---|---|
| Paired comparison of dense, hybrid, inbound context (dense/hybrid/BM25-only) on a large held-out sample | **Done**: 1,000 questions (800 never used before), 55,372-paragraph corpus |
| LLM context from the full article (dense/hybrid/BM25-only), plus inbound+LLM combined | **Done on a 300-question / 2,953-paragraph corpus**; the 55k corpus would need about 39 h of local generation |
| Query rewriting | **Done on the 200 published questions** by replaying the cached Gemini responses (0 API calls). Not run on new questions: that needs paid or quota-limited API calls that were not approved |
| Stage-level effects, uncertainty, latency, indexing cost, leakage, hallucination | **Done**, below |
| Reproducible | **Yes**: commands at the end; the published baselines reproduce exactly |

## Final pipeline (what the code runs)

1. **Corpus:** one unit per HotpotQA Wikipedia lead paragraph, indexed as `title. paragraph`, deduplicated by title.
2. **Optional index-time context** (contextual retrieval): text appended after the paragraph, used **only** for the E5 embedding and BM25. The cross-encoder and the second hop see the original paragraph.
   - `inbound`: up to 3 sentences from other corpus paragraphs that mention this title (no LLM; sources chosen alphabetically).
   - `situated`: a short context written by local Qwen2.5-3B from the article as of 2017-10-01, using Anthropic's prompt.
3. **First stage:** E5-base-v2 dense top 50, and for hybrid also BM25 top 50, fused with reciprocal-rank fusion (RRF, k=60) into 50 candidates.
4. **Reranking:** the fine-tuned MiniLM cross-encoder scores the 50 candidates against the question.
5. **Second hop:** for each of the top-2 reranked passages, follow exact title mentions in its text; if there are none, search again with "question + Known context: passage". Candidates are reranked against that contextual query.
6. **Final order:** the 2 first-hop anchors, then the best new passage from each branch, then everything else by original-question reranker score. **Final top-2 therefore always equals reranked top-2.**
7. **Optional query rewriting:** Gemini proposes up to 2 follow-up questions grounded in the top-5 evidence, each with an exact quote. Follow-up results take up to 2 slots after the top 3 of the baseline.

**Recommended default:** hybrid + reranker + second hop, plus query rewriting when about 5 s/question is acceptable. Add `inbound` context to BM25 only if candidate recall or top-2 matters (for example, with no second hop or a 2-passage reader). It costs 18 s with no re-embedding, but it does not improve final top-5. LLM context is **not recommended**: about 2.6 s/passage to generate, and no reproducible gain.

## Evaluation design

| Tier | Questions | Corpus | Configurations |
|---|---|---|---|
| **A (main)** | 1,000 validation rows `[5050, 6050)`: 200 used in earlier runs plus **800 never used** | 55,372 paragraphs pooled from rows `[0, 6050)` | dense, hybrid, ± inbound context (both indexes / BM25 only) |
| **B (LLM context)** | 300 rows `[5050, 5350)`: 100 used in the earlier sample plus **200 never used** | 2,953 paragraphs from those rows | dense/hybrid × {plain, inbound, situated, inbound+situated}, plus BM25-only variants |
| **R (rewrite)** | the published 200 rows `[5050, 5250)` | the published 48,466-paragraph index | dense, hybrid, ± inbound, query rewrite ± inbound (cached Gemini only) |

Shared settings in every tier: same encoder, the bundled reranker (sha256 identical to the published one), 50 candidates, 2 hops, RRF k=60, Apple M1 Pro (MPS), configuration order rotated per question. Within a tier, every configuration uses the same questions and the same paragraphs in the same order; only the indexed text differs. Rows `[5050, 6050)` were not used to train or select the reranker, the encoder or the rewrite prompt.

**Metric:** "both gold" = both annotated supporting paragraphs appear at that stage. Uncertainty is a paired 95% bootstrap interval (10,000 resamples) on the per-question difference. Well over 100 intervals are reported; at that count a few intervals will exclude zero by chance alone, so isolated borderline results should be treated as noise.

## Tier A: 1,000 questions, 55k paragraphs

| Stage (both gold) | dense | dense + inbound | hybrid | hybrid + inbound | hybrid + inbound in BM25 only |
|---|---:|---:|---:|---:|---:|
| E5 top 50 | 84.5% | 90.7% | 84.5% | 90.7% | 84.5% |
| BM25 top 50 | – | – | 73.2% | 86.4% | 86.4% |
| Candidates (fused) top 50 | 84.5% | **90.7%** | 84.6% | **92.3%** | **92.7%** |
| Reranked top 2 (= final top 2) | 52.3% | 53.8% | 52.3% | **54.7%** | 54.1% |
| Reranked top 5 | 71.4% | **75.3%** | 71.9% | **75.6%** | **75.9%** |
| After second hop (pool) | 95.4% | 96.3% | 95.5% | 96.5% | 96.5% |
| **Final top 5** | 85.9% | 86.3% | 86.7% | 86.7% | 86.6% |
| Final top 10 | 91.3% | 91.9% | 91.9% | 91.7% | 92.0% |
| Final top 20 | 93.6% | 94.4% | 94.1% | 94.8% | 94.9% |
| Mean / p90 latency (s) | 0.308 / 0.432 | 0.307 / 0.431 | 0.324 / 0.456 | 0.327 / 0.462 | 0.323 / 0.467 |

Paired differences against the matching plain configuration, in points (1,000 questions):

| Comparison | Candidates | Reranked top 2 | Reranked top 5 | Final top 5 | Final top 10 | Final top 20 |
|---|---:|---:|---:|---:|---:|---:|
| dense + inbound | **+6.2** [+4.4, +8.1] | **+1.5** [+0.2, +2.8] | **+3.9** [+2.2, +5.5] | +0.4 [−0.3, +1.1] | +0.6 [−0.1, +1.3] | +0.8 [+0.1, +1.6] |
| hybrid + inbound | **+7.7** [+5.8, +9.6] | **+2.4** [+1.1, +3.7] | **+3.7** [+2.2, +5.2] | 0.0 [−0.8, +0.8] | −0.2 [−0.9, +0.5] | +0.7 [0.0, +1.5] |
| hybrid + inbound in BM25 only | **+8.1** [+6.4, +9.9] | **+1.8** [+0.8, +2.9] | **+4.0** [+2.6, +5.4] | −0.1 [−0.6, +0.3] | +0.1 [−0.4, +0.6] | +1.0 [+0.3, +1.8] |

On the **800 never-used questions** alone, the effects are the same within a fraction of a point: hybrid + inbound gives candidates +7.6 [+5.6, +9.8], top-2 +2.5 [+1.1, +4.0], final top-5 +0.3 [−0.6, +1.1].

**Reading by stage:** context helps where retrieval is lexical or embedding-based (BM25 recall +13 points), and less after the cross-encoder, which ignores the context. Nothing changes after the second hop: 95–97% of questions already have both gold paragraphs in the expanded pool, and final ordering depends on the second-hop branches, not on first-stage recall.

## Tier B: LLM context from the full article, 300 questions

| Both gold | dense | + inbound | + situated | + both | hybrid | + inbound | + situated | + both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Candidates top 50 | 95.0% | 98.3% | 95.7% | 98.3% | 95.7% | 98.7% | 96.0% | 99.0% |
| Final top 2 | 61.0% | 64.0% | 63.7% | 64.0% | 63.7% | 64.0% | 64.0% | 64.0% |
| Final top 5 | 95.0% | 95.0% | 95.0% | 95.3% | 95.0% | 95.0% | 95.7% | 95.7% |

Paired top-2 differences against plain dense, in points:

| Subset | dense + situated | dense + inbound | dense + both |
|---|---:|---:|---:|
| 100 questions from the earlier sample | **+7.0** [+2, +12] | +4.0 [0, +9] | +7.0 [+2, +13] |
| **200 never-used questions** | **+0.5 [−1.0, +2.0]** | +2.5 [0, +5.0] | +1.0 [−1.5, +3.5] |
| All 300 | +2.7 [+0.7, +4.7] | +3.0 [+0.7, +5.3] | +3.0 [+0.7, +5.7] |

- **Negative result:** the earlier situated-context gain (66% → 73%) reproduces on its own 100 questions, even with the corpus tripled, but **not on 200 fresh questions**. On held-out data, no stage shows a clear situated-context gain; the largest is reranked top-5, +1.0 [0, +2.5].
- For hybrid, none of the three contexts changes final top-2 or top-5: all intervals include zero.
- Combining inbound and situated context adds nothing beyond inbound alone.
- This corpus is small, so final top-5 sits at about 95% for every configuration and only the earlier stages can discriminate.

## Tier R: query rewriting (cached Gemini, 200 questions, 48k paragraphs)

| Comparison | Final top 5 | Final top 10 | Status |
|---|---:|---:|---|
| query rewrite vs hybrid | **+4.0** [+1.0, +7.0] (9 wins, 1 loss) | **+3.0** [+1.0, +5.5] | All 200 cache hits; reproduces the published 94.0% exactly |
| query rewrite + inbound vs query rewrite | −2.5 [−5.5, 0.0] | −2.0 [−4.0, −0.5] | **Invalid comparison:** 110/200 rewrites missed the cache because inbound context changed the evidence, so those questions fell back to plain hybrid |

The rewrite gain appears only after the second hop (candidates and reranked top-5 are unchanged by design). The combination with context **remains untested**: measuring it needs about 110 new Gemini calls.

## Latency and indexing cost

| | Plain | Inbound | Situated (LLM) |
|---|---:|---:|---:|
| Query latency (Tier A, mean) | 0.31–0.32 s | unchanged (±0.003 s) | unchanged (Tier B) |
| Context generation | – | 18 s for 55k paragraphs (CPU) | 2.57 s/paragraph local LLM: 2 h 2 min for 2,854 paragraphs; ≈ 39 h for 55k |
| Source fetch | – | none | Wikipedia API at 2017 snapshot, rate-limited: ≈ 3.5 s/article |
| LLM tokens | – | 0 | 3.45 M prompt + 0.14 M output for 2,854 paragraphs |
| Paragraphs that change | – | 22% (12,373/55,372) | 97% (2,854/2,953) |
| Re-embedding | – | 4.1 min (only changed paragraphs; 43k vectors reused) | 50 s for 2.9k |
| Mean E5 tokens per paragraph | 126 | 145 (+15%) | 170 (+32%) |
| E5 throughput (same sample) | 55–60 /s | −16% | −10% |
| Money | $0 | $0 | $0 (local) |
| Query rewrite | – | – | ≈ 5 s/question Gemini latency (published measurement); cache replay is not a latency measurement |

## Data leakage and hallucinated context

- **Label leakage: none by construction.** Context builders read only paragraph titles and texts (plus, for situated context, the 2017 article). They never read questions, answers, supporting facts or corpus order. Tests cover this (`tests/test_context.py`).
- **Answer appearing in context:** in Tier A, the gold answer appears in a gold paragraph's inbound context, but not in its own text, for 62/1,000 questions. This is real corpus information (another article states the fact), not leakage. It explains part of the candidate-stage gain, and HotpotQA's hyperlink-based question construction makes it unusually common.
- **Hallucination (situated context):**
  - 2.5% of contexts (72/2,854) contain entities (capitalised words, numbers) that are not in the source article.
  - The answer appeared in a situated gold context but not in its own paragraph for 1 question. Manual check: a faithful paraphrase ("massacre … at Jallianwala Bagh" → "Jallianwala Bagh massacre"), so **0 confirmed injections of model knowledge**.
  - The `support` score in `final-evaluation.json` is meaningful only for situated context. Inbound context quotes *other* articles, so a low score there is expected and is not hallucination.
- **Corpus caveats:** each tier's corpus is pooled from validation rows that include the evaluated questions' own paragraphs, as in the published benchmark. Real deployments would search all of Wikipedia.

## Untested combinations and limitations

- Query rewriting with any context index (needs about 110 Gemini calls); query rewriting on the 800 fresh questions (needs about 800 calls); situated context with query rewriting.
- Situated context on the 55k corpus (≈ 39 h of local generation plus rate-limited fetching; an offline 2017 dump is the practical route).
- Context with **one hop** (`hops=1`). That is where the candidate and top-2 gains would matter most; it was not benchmarked here.
- Context passed to the cross-encoder, or a reranker or encoder fine-tuned with context.
- Larger LLMs, or full-length articles beyond the first 6,000 characters.
- Answer exact match / F1 with a reader model.
- Every tier draws from one HotpotQA validation window, so results may not transfer to other corpora. Bridge questions were built from hyperlinks, which favours link-derived context.

## Reproduce

```bash
# Tier R: the published index and its rewrite cache are preserved in the sibling hotpotqa-rag-archive folder
P=../hotpotqa-rag-archive/artifacts/three-architectures-200-20261023
python scripts/compare_contextual.py --base $P/index --ctx inbound=artifacts/benchmark-index-ctx \
  --rewrite-cache $P/rewrite-cache --n 200 --offset 5050 --range-size 200 --seed 20261023 \
  --dataset-limit 5250 --cost-sample 300 --out artifacts/evalR-rewrite-200
# Tier A
python scripts/build_index.py --n 6050 --reuse-embeddings $P/index --out artifacts/evalA-base
python scripts/build_index.py --passages-from artifacts/evalA-base --context inbound --reuse-embeddings artifacts/evalA-base --out artifacts/evalA-inbound
python scripts/compare_contextual.py --base artifacts/evalA-base --ctx inbound=artifacts/evalA-inbound --n 1000 --offset 5050 \
  --range-size 1000 --seed 20261130 --dataset-limit 6050 --subset seen200=5050:5250 --subset fresh800=5250:6050 --out artifacts/evalA-1000
# Tier B: see artifacts/run-eval.sh steps; build_situated_context.py then build_index.py --context-file, then compare_contextual.py
```

Machine-readable summaries for every tier, including all stage metrics, paired intervals, cost and audits, are in [final-evaluation.json](final-evaluation.json). Earlier, smaller analyses are in [contextual-retrieval.md](contextual-retrieval.md).
