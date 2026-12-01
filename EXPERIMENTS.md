# Experiments

Index of retrieval experiments. Each entry links its full record; results are retrieval metrics on HotpotQA validation slices, not answer accuracy.

| Date | Question | Outcome | Record |
|---|---|---|---|
| 2026-10-23 | Dense vs hybrid (E5 + BM25/RRF) vs hybrid + Gemini query rewrite, 200 questions | Rewrite best @5 (94.0% vs 90.0% hybrid, 89.5% dense), about 12x slower | [results/benchmark-results.md](results/benchmark-results.md) |
| 2026-11-29 | Does index-time context (inbound-mention sentences, contextual retrieval) help? Same 200 questions and corpus | Top-2 +3.5 pts dense (CI +1.0 to +6.5); first-hop coverage +6 to +9 pts; @5 unchanged; latency unchanged; +15% index tokens | [results/contextual-retrieval.md](results/contextual-retrieval.md) |
| 2026-11-29 | Situated context from the full 2017 Wikipedia article (Anthropic prompt, local Qwen2.5-3B), 100 questions / 988-paragraph corpus | Top-2 +7 pts dense (CI +2 to +13), +4 hybrid (CI +1 to +8); top-5 saturated (98%); 2.6% of contexts contain unsupported entities; ≈34 h to scale to 48k locally | [results/contextual-retrieval.md](results/contextual-retrieval.md#situated-context-from-the-full-source-article-anthropics-method-controlled-sample) |
| 2026-11-30 | Final paired evaluation: 1,000 questions / 55k paragraphs (800 never used), 300-question LLM-context tier, cached query-rewrite tier; stage-level metrics | Rewrite is the only final top-5 gain (+4.0, CI +1 to +7). Inbound context: candidates +6 to +8, final top-5 0.0. Situated LLM context: no gain on 200 fresh questions (+0.5, CI −1 to +2); the earlier +7 does not replicate | [results/final-evaluation.md](results/final-evaluation.md) |
| 2026-11-30 | Retrieval accuracy (both gold), macro precision/recall/F1 @2/5/10, recomputed from the saved final-evaluation rankings (1,000 + 300 + 200 questions; no new runs) | Hybrid + inbound: Acc@2 +2.4 (CI +1.1 to +3.7), F1@2 +1.5; no change @5/@10. Situated LLM context: no gain on 200 fresh questions. Query rewrite: Acc@5 +4.0, F1@5 +1.0. Answer EM/F1: unavailable (no predictions exist) | [results/retrieval-prf.md](results/retrieval-prf.md) |

## Open ideas

- Measure answer EM/precision/recall/F1 with top-2 evidence, where the contextual gain is concentrated: `scripts/answer_contextual.py` is ready (local reader, $0, about 1 h for 1,000 questions × 4 conditions); not run yet.
- Benchmark context with one hop (hops=1), where the candidate and top-2 gains matter most. A plain and inbound index pair over validation rows [0, 7405) (66,581 paragraphs) is already built in this worktree's ignored `artifacts/evalL-*` and `compare_contextual.py --one-hop` is ready; the retrieval run (about 1–2 h) was not started.
- Query rewriting combined with a context index, and on fresh questions (needs approved Gemini calls).
