# Retrieval accuracy, precision, recall and F1 for contextual retrieval

**Scope: retrieval only.** Every metric below scores which paragraphs were retrieved. Answer-level exact match, precision, recall and F1 are **unavailable**, because no paired answer predictions exist for these runs (see the last section).

## Headline

- **Larger than 200 questions:** the main tier has **1,000 questions** (800 never used before) over a 55,372-paragraph corpus, plus a 300-question tier for LLM-written context and the 200-question query-rewrite tier. 1,000 distinct questions and 9,700 configuration × question records in total.
- **Inbound-mention context improves only the top 2.** Hybrid + inbound: accuracy@2 **+2.4 points** [+1.1, +3.7], F1@2 **+1.5** [+0.8, +2.1] on 1,000 questions; the 800 fresh questions give the same result. At k = 5 and k = 10, every interval includes zero.
- **LLM-written situated context shows no gain on fresh questions** (200 never-used questions, all intervals include zero).
- **Query rewriting is the only method that raises top-5:** accuracy@5 +4.0 [+1.0, +7.5], F1@5 +1.0 [+0.1, +2.0] (200 questions, cached Gemini responses, $0).
- **Answer-level EM, precision, recall and F1 are not available:** no reader predictions exist for these runs. They were not computed and are not estimated here.

No retrieval, embedding or model call was rerun for this report: every number is recomputed from the saved per-question rankings of the final evaluation ([final-evaluation.md](final-evaluation.md)). The accuracy column reproduces that report's "both gold" numbers exactly.

## What is predicted and what is scored

| | Retrieval metrics (this report) | Answer metrics (not available) |
|---|---|---|
| **Prediction** | The top-k paragraphs of the final ranking (after reranking and the second hop), identified by Wikipedia title | The short answer string a reader model writes from the retrieved paragraphs |
| **Target** | The 2 gold supporting paragraphs of the question (titles in HotpotQA `supporting_facts`) | The gold answer string |
| **Precision@k** | gold found in top k / k | shared tokens / predicted tokens |
| **Recall@k** | gold found in top k / 2 | shared tokens / gold tokens |
| **F1@k** | 2PR / (P + R) | 2PR / (P + R) |
| **Accuracy** | Question-level exact evidence accuracy: Accuracy@k = 1 if **both** gold paragraphs are in the top k, else 0 | Exact match (EM) after normalization |
| **Status** | Computed | Not computed: no predictions exist |

- **Averaging:** each metric is computed per question, then averaged over questions (macro average). Denominator = every question in the tier; all have 2 gold paragraphs.
- **Gold set:** the 2 distinct paragraph titles in the question's `supporting_facts`; every evaluated question has exactly 2.
- **@k:** only the first k paragraphs of the final ranking count; the corpus is deduplicated by title, so the top k holds k distinct paragraphs. Cutoffs: k = 2, 5, 10. Final top-2 always equals reranked top-2 by design of the pipeline.
- **Uncertainty:** paired 95% bootstrap interval (10,000 resamples) on the per-question difference from the matching plain baseline (`dense_*` vs. `dense_base`, `hybrid_*` vs. `hybrid_base`). Intervals can differ by about 0.5 points from final-evaluation.md because the bootstrap seed differs.
- ⚠️ **Precision and F1 add little information here.** With exactly 2 gold paragraphs and a fixed k, P@k, R@k and F1@k are all fixed functions of how many gold paragraphs were found (0, 1 or 2). At k = 2 they are identical. Precision@k cannot exceed 2/k (40% at k = 5, 20% at k = 10). **Accuracy (both gold) is the strictest and most informative retrieval metric**; F1 gives partial credit for finding 1 of 2.
- These are **paragraph-level** metrics. HotpotQA's official supporting-fact EM/F1 is sentence-level, so the numbers are not comparable to the HotpotQA leaderboard.

## Main comparison: Tier A, 1,000 questions, 55k paragraphs

| Configuration | Acc@2 | P@2 = R@2 = F1@2 | Acc@5 | P@5 | R@5 | F1@5 | Acc@10 | P@10 | R@10 | F1@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense (baseline) | 52.3 | 74.5 | 85.9 | 36.9 | 92.2 | 52.7 | 91.3 | 19.1 | 95.3 | 31.8 |
| hybrid (baseline) | 52.3 | 74.6 | 86.7 | 37.0 | 92.5 | 52.8 | 91.9 | 19.1 | 95.4 | 31.8 |
| dense + inbound | 53.8 | 75.3 | 86.3 | 36.9 | 92.3 | 52.7 | 91.9 | 19.1 | 95.5 | 31.8 |
| hybrid + inbound | **54.7** | **76.0** | 86.7 | 37.0 | 92.6 | 52.9 | 91.7 | 19.1 | 95.5 | 31.8 |
| hybrid + inbound in BM25 only | 54.1 | 75.6 | 86.6 | 37.0 | 92.5 | 52.9 | 92.0 | 19.1 | 95.6 | 31.9 |

All values in %. Differences in points [95% interval]:

| Configuration | vs. | ΔAcc@2 | ΔF1@2 | ΔAcc@5 | ΔF1@5 | ΔAcc@10 | ΔF1@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| dense + inbound | dense | **+1.5** [+0.2, +2.8] | **+0.9** [+0.1, +1.6] | +0.4 [−0.3, +1.1] | +0.1 [−0.2, +0.3] | +0.6 [−0.1, +1.3] | +0.1 [−0.1, +0.2] |
| hybrid + inbound | hybrid | **+2.4** [+1.1, +3.7] | **+1.5** [+0.8, +2.1] | 0.0 [−0.8, +0.8] | +0.1 [−0.2, +0.4] | −0.2 [−0.9, +0.5] | 0.0 [−0.1, +0.2] |
| hybrid + inbound in BM25 only | hybrid | **+1.8** [+0.8, +2.9] | **+1.1** [+0.5, +1.7] | −0.1 [−0.5, +0.3] | +0.1 [−0.1, +0.3] | +0.1 [−0.4, +0.6] | +0.1 [0.0, +0.2] |

**800 never-used questions only:** hybrid + inbound ΔAcc@2 +2.5 [+1.1, +3.9], ΔF1@2 +1.5 [+0.8, +2.2], ΔAcc@5 +0.2 [−0.6, +1.1]. Same conclusion.

## LLM-written context: Tier B, 300 questions, 2,953 paragraphs

The corpus is small, so top-5 is saturated (93–96%) and only k = 2 can discriminate. On the **200 never-used questions**:

| Configuration | Acc@2 | F1@2 | Acc@5 | F1@5 | ΔAcc@2 vs. baseline | ΔF1@2 vs. baseline |
|---|---:|---:|---:|---:|---:|---:|
| dense (baseline) | 59.5 | 79.0 | 93.5 | 55.1 | | |
| dense + inbound | 62.0 | 80.2 | 93.5 | 55.1 | +2.5 [0.0, +5.5] | +1.2 [0.0, +2.8] |
| dense + situated (LLM) | 60.0 | 79.5 | 93.5 | 55.1 | +0.5 [−1.0, +2.5] | +0.5 [−0.5, +1.5] |
| dense + both | 60.5 | 79.5 | 94.0 | 55.3 | +1.0 [−1.5, +3.5] | +0.5 [−0.8, +1.8] |
| hybrid (baseline) | 62.0 | 80.0 | 93.5 | 55.0 | | |
| hybrid + inbound | 62.0 | 80.0 | 93.5 | 55.1 | 0.0 [−2.5, +2.5] | 0.0 [−1.2, +1.2] |
| hybrid + situated (LLM) | 61.5 | 80.0 | 94.0 | 55.3 | −0.5 [−2.5, +1.0] | 0.0 [−1.0, +1.0] |
| hybrid + both | 62.0 | 80.2 | 94.0 | 55.3 | 0.0 [−2.5, +2.5] | +0.2 [−1.0, +1.5] |

On all 300 questions, dense + situated reaches ΔAcc@2 +2.7 [+0.7, +4.7], but that gain comes from the 100 questions where it was first observed; it does not replicate on the fresh 200.

## Query rewriting: Tier R, 200 questions, 48k paragraphs

| Configuration | Acc@2 | F1@2 | Acc@5 | F1@5 | Acc@10 | F1@10 | ΔAcc@5 vs. hybrid | ΔF1@5 vs. hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hybrid (baseline) | 59.0 | 78.2 | 90.0 | 54.1 | 94.0 | 32.3 | | |
| hybrid + inbound | 61.5 | 79.8 | 89.5 | 54.0 | 94.5 | 32.4 | −0.5 [−1.5, 0.0] | −0.1 [−0.7, +0.3] |
| query rewrite | 59.0 | 78.2 | **94.0** | **55.1** | **97.0** | **32.8** | **+4.0** [+1.0, +7.5] | **+1.0** [+0.1, +2.0] |

⚠️ **Query rewrite + inbound is excluded as invalid.** 110 of its 200 rewrites missed the cache (the inbound context changed the evidence, so the cached prompt no longer matched) and those questions silently fell back to plain hybrid. Its scores are not evidence about combining rewriting with context, and its paired differences are not reported. The script labels this row `INVALID` in the full tables and computes no differences for it.

## Answer-level metrics: status

- **Not available.** No answer predictions exist for any configuration in these runs: the archived `answer-cache` folders are empty and a reader smoke test produced no generations. Retrieval scores must not be read as answer accuracy.
- **Ready to run:** `scripts/answer_contextual.py` (local Qwen2.5-3B reader via mlx-lm, $0, uncommitted) and `src/rag/answer_metrics.py` (official HotpotQA normalization; EM, precision, recall, F1) score the same records. A 1,000-question run with 4 conditions (hybrid, hybrid + inbound, gold-paragraph oracle, no-passage closed book) is about 4,000 local generations, roughly 1 h. It was not started, to keep this evaluation lightweight.

## Reproduce

```bash
A="../hotpotqa-multihop-rag-contextual/artifacts"   # records from final-evaluation.md
.venv/bin/python scripts/retrieval_prf.py \
  --tier A=$A/evalA-1000/records.jsonl --subset A:fresh800=5250:6050 \
  --tier B=$A/evalB-300/records.jsonl --subset B:fresh200=5150:5350 \
  --tier R=$A/evalR-rewrite-200/records.jsonl --out results/retrieval-prf
# writes results/retrieval-prf.json and results/retrieval-prf-tables.md (this report is hand-written)
```

Runs in about 7 s on CPU. Full tables for every configuration, cutoff and subset (generated by the script) are in [retrieval-prf-tables.md](retrieval-prf-tables.md), machine-readable values in [retrieval-prf.json](retrieval-prf.json).
