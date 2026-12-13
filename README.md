# Persian RAG Benchmark — بنچمارک ارزیابی RAG فارسی

[![CI](https://github.com/AtillaAiGroup/persian-rag-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/persian-rag-benchmark/actions/workflows/ci.yml)

An open, reproducible benchmark for Persian retrieval-augmented generation: an **original Persian QA dataset** (written for this repo, MIT), an evaluation harness, and a from-scratch BM25 baseline with **measured** results. Zero dependencies, pure Python ≥ 3.10.

بنچمارکی باز و بازتولیدپذیر برای سنجش سامانه‌های RAG فارسی: دیتاست پرسش‌وپاسخ فارسی اصیل، هارنس ارزیابی و خط مبنای BM25 با نتایج واقعی اندازه‌گیری‌شده.

## Dataset | دیتاست

- **24 documents** (`data/documents.jsonl`): 16 topical Persian documents + 8 distractor documents, all written originally for this benchmark.
- **74 questions** (`data/qa.jsonl`): 64 answerable questions with gold answer, supporting document id and supporting span; 10 unanswerable questions for refusal testing.
- See [DATASET_CARD.md](DATASET_CARD.md) for construction, licensing and limitations.

## Metrics | معیارها

Retrieval: Recall@1/3/5, MRR, nDCG@5 · Answer: Exact Match, token F1, supporting-span hit · Citation accuracy · Refusal accuracy.

## Leaderboard | جدول نتایج

Measured by actually running the harness in this repo (`atillai-ragbench run --data data`). No fabricated numbers — reproduce them yourself.

| System | Recall@1 | Recall@5 | MRR | nDCG@5 | Answer F1 | Span hit | Citation acc. | Refusal acc. |
|---|---|---|---|---|---|---|---|---|
| BM25 (this repo) + extractive sentence answer | 1.000 | 1.000 | 1.000 | 1.000 | 0.450 | 0.938 | 1.000 | 0.800 |

**Honest reading:** the corpus is small and questions share vocabulary with their documents, so lexical retrieval saturates — Recall/MRR do not yet discriminate systems. The discriminative signals today are answer F1 (0.450; exact match is 0.000 because the baseline returns a full sentence, not the short gold phrase), span hit and refusal accuracy. Harder questions, paraphrases and larger corpora are exactly the contributions this benchmark invites.

## Quickstart

```bash
pip install .
atillai-ragbench run --data data
atillai-ragbench search "پارامتر k1 در BM25 چه چیزی را کنترل می‌کند؟" --data data
```

## Submit your system | ارسال سامانه شما

Run your retriever/reader over `data/qa.jsonl`, compute the same metrics with `persian_rag_benchmark.metrics`, and open a PR adding your row to the leaderboard with a link to your code. Rows without reproducible code are not merged.

## Production version | نسخه تولیدی

This benchmark is the open evaluation core of AtillAI's Persian RAG work. Production systems — hybrid retrieval, reranking, grounded generation with citations, refusal tuning — are built by [AtillAI](https://atillai.ir).

## License

MIT — dataset and code. By [AtillAI](https://atillai.ir).
