# Experiments

Index of retrieval experiments. Each entry links its full record; results are retrieval metrics on HotpotQA validation slices, not answer accuracy.

| Date | Question | Outcome | Record |
|---|---|---|---|
| 2026-10-23 | Dense vs hybrid (E5 + BM25/RRF) vs hybrid + Gemini query rewrite, 200 questions | Rewrite best @5 (94.0% vs 90.0% hybrid, 89.5% dense), about 12x slower | [results/benchmark-results.md](results/benchmark-results.md) |
| 2026-11-29 | Does index-time context (inbound-mention sentences, contextual retrieval) help? Same 200 questions and corpus | Top-2 +3.5 pts dense (CI +1.0 to +6.5); first-hop coverage +6 to +9 pts; @5 unchanged; latency unchanged; +15% index tokens | [results/contextual-retrieval.md](results/contextual-retrieval.md) |

## Open ideas

- Re-run the contextual comparison on a larger, disjoint validation slice.
- Measure answer EM/F1 with top-2 evidence, where the contextual gain is concentrated.
- LLM-written context (Anthropic's original method) once a budgeted API key is available.
