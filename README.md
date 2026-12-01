# HotpotQA Multi-Hop RAG

[![CI](https://github.com/Farfire/hotpotqa-multihop-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Farfire/hotpotqa-multihop-rag/actions/workflows/ci.yml)

An end-to-end, reproducible retrieval-augmented generation (RAG) system for HotpotQA. It combines dense and lexical search, a fine-tuned reranker, two-hop evidence expansion, and optional evidence-grounded query rewriting and contextual retrieval.

## Architecture & Technologies Used

- **Dense embeddings and vector search:** `intfloat/e5-base-v2` encodes questions and Wikipedia paragraphs; **FAISS** retrieves nearest neighbors.
- **Sparse lexical search and hybrid fusion:** **BM25** retrieves keyword matches; **Reciprocal-Rank Fusion (RRF)** combines dense and sparse rankings.
- **Fine-tuned cross-encoder reranker:** `cross-encoder/ms-marco-MiniLM-L6-v2`, fine-tuned with HotpotQA hard negatives, reranks candidate paragraphs.
- **Multi-hop (2-hop) retrieval:** follows exact title mentions from top-ranked evidence, then reranks the second-hop candidates against the question and first-hop context.
- **Evidence-grounded query rewriting:** **Gemini** proposes follow-up queries only when retrieved quotes support an entity link; the new evidence is merged with the original ranking.
- **Contextual retrieval (ablated):** tests free inbound-mention context and Anthropic-style situated context generated locally by **Qwen2.5-3B**. Context is appended at indexing time for E5/BM25; the reranker and second hop use the original paragraph text.

## Results & Query Latency

Both-gold accuracy is the percentage of questions for which **both supporting paragraphs** appear in the final top-k. These are paragraph-retrieval metrics, not answer accuracy; answer-level metrics were not measured. Accuracy and F1 are shown side by side because F1 gives partial credit when only one of the two evidence paragraphs is found.

| Method (200-question paired slice) | Both gold @2 | Both gold @5 | Both gold @10 | F1 @2 | F1 @5 | F1 @10 | Mean query latency | p90 query latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense E5 + reranker + 2-hop | 60.0% | 89.5% | 92.0% | 78.5% | 53.9% | 31.9% | 0.277 s | 0.374 s |
| Hybrid E5 + BM25/RRF + reranker + 2-hop | 59.0% | 90.0% | 94.0% | 78.2% | 54.1% | 32.3% | 0.291 s | 0.408 s |
| Hybrid + evidence-grounded Gemini rewrite | 59.0% | **94.0%** | **97.0%** | 78.2% | **55.1%** | **32.8%** | **4.740 s** | Not reported |

Dense and hybrid mean/p90 are from the paired final-evaluation run; Gemini mean is from the successful-call benchmark. The rewrite report does not publish p90. Rewriting improved both-gold top-5 by **4.0 points** over hybrid (95% paired interval: +1.0 to +7.5); only 78/200 questions received a grounded follow-up. See the [benchmark](results/benchmark-results.md), [1,000-question final evaluation](results/final-evaluation.md), and [retrieval precision/recall/F1 report](results/retrieval-prf.md) for methods, uncertainty, and limitations.

### Contextual retrieval ablation (1,000 questions)

Free inbound-mention context improved candidate recall by **6–8 points** and reranked top-5 by about **4 points**, but final top-5 changed by **0.0 points** for hybrid and final top-10 by −0.2 points: the second hop already recovered those passages. On 200 fresh questions, local Qwen2.5-3B situated context showed no clear top-2 gain (+0.5 points; interval −1.0 to +2.5). These results do not support a final-ranking benefit from contextual retrieval in this two-hop setup.

All methods share `intfloat/e5-base-v2` and the included hard-negative-trained cross-encoder. Device selection uses Apple MPS when available, then NVIDIA CUDA, then CPU.

## Contextual retrieval (optional index-time context)

`build_index.py --context inbound` appends, to each passage's indexed text, sentences from other passages that mention its title. `scripts/build_situated_context.py` instead writes Anthropic-style context from the full 2017 Wikipedia article with a local LLM, passed to the index builder with `--context-file`. Context feeds E5 and BM25 only.

In a paired evaluation on 1,000 questions, inbound context raised candidate recall by 6–8 points and reranked top-5 by about 4 points, but **did not change final top-5**: the second hop already recovers those passages. LLM context showed no gain on fresh questions. Query rewriting remains the only method that raises final top-5. Full results, the final pipeline and limitations are in [the final evaluation](results/final-evaluation.md).

## Quick start

Python 3.10+ is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
# macOS only: let FAISS and PyTorch share one OpenMP runtime
python scripts/fix_macos_openmp.py
python scripts/build_index.py --n 200 --out artifacts/demo-index
```

The index command downloads HotpotQA validation data, deduplicates its Wikipedia paragraphs, embeds them, and creates a local FAISS index. The first run also downloads E5 model weights. A 200-question demo index is small and useful for trying the app; use `--n 5000` for a broader corpus. The published benchmark used a separate 48,466-paragraph index, which is intentionally not committed.

### Retrieve passages using each method

```bash
python scripts/ask.py "Which writer was born first, Jane Austen or Charles Dickens?" --index artifacts/demo-index --architecture dense --no-answer
python scripts/ask.py "Which writer was born first, Jane Austen or Charles Dickens?" --index artifacts/demo-index --architecture hybrid --no-answer
```

Query rewriting additionally needs `google-genai` and `GEMINI_API_KEY`:

```bash
python -m pip install -e '.[gemini]'
export GEMINI_API_KEY="your-key"
python scripts/ask.py "Which writer was born first, Jane Austen or Charles Dickens?" --index artifacts/demo-index --architecture query_rewrite --no-answer
```

To have Gemini answer from the retrieved passages, omit `--no-answer`. Answer generation also uses `GEMINI_API_KEY`. For a complete benchmark-like query, build a larger index; the demo index may not contain the required evidence.

## Run tests and checks

```bash
pytest
ruff check .
```

## Reproduce the 200-question retrieval comparison

This benchmark compares all three methods on the same 200 validation questions. It requires a larger corpus than the quick-start demo and calls Gemini for query rewrites. To reproduce the published corpus scope, first build the index over validation rows `[0, 5000)`:

```bash
python scripts/build_index.py --n 5000 --split validation --out artifacts/benchmark-index
```

Then run the comparison:

```bash
python scripts/compare_architectures.py \
  --n 200 --offset 5050 --range-size 200 --seed 20261023 \
  --dataset-limit 5250 --index artifacts/benchmark-index \
  --out artifacts/benchmark-run --no-answers
```

The script writes incremental per-question records, settings, a summary, and a Markdown report to `--out`, so interrupted runs retain completed work. Set `GEMINI_API_KEY` before running because only the query-rewrite architecture calls Gemini. These commands download the validation rows and model weights if they are not cached. Index creation for a 48k-paragraph corpus is memory- and time-intensive.

## Repository map

- `src/rag/` — data loading, E5 encoding, FAISS, BM25/RRF, reranking, and the three architecture functions.
- `scripts/ask.py` — retrieve passages for one question and optionally generate a grounded answer.
- `scripts/build_index.py` — build a local paragraph index.
- `scripts/fix_macos_openmp.py` — macOS-only repair for duplicate OpenMP runtimes inside this virtual environment.
- `scripts/compare_architectures.py` — resumable paired retrieval evaluation.
- `scripts/compare_contextual.py` — paired benchmark of plain vs contextual indexes.
- `src/rag/context.py` — leakage-free index-time context from inbound title mentions.
- `models/reranker-hardneg/` — the 87 MiB fine-tuned cross-encoder checkpoint used by the reported benchmark.
- `results/benchmark-results.md` — final benchmark and latency findings.

## Data, models, and credentials

HotpotQA is downloaded from [Hugging Face Datasets](https://huggingface.co/datasets/hotpotqa/hotpot_qa); the dataset and source Wikipedia text retain their upstream terms. E5-base-v2 is downloaded from [intfloat/e5-base-v2](https://huggingface.co/intfloat/e5-base-v2) under MIT. The reranker starts from [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (Apache-2.0) and is fine-tuned on HotpotQA training examples; its checkpoint is included here. See [NOTICE.md](NOTICE.md).

Never commit API keys. Set `GEMINI_API_KEY` as an exported shell variable; `.env` files are ignored by Git but are not loaded automatically. Retrieval-only methods do not need an API key; query rewriting and answer generation do.
