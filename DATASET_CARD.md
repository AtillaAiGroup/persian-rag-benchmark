# Dataset Card — Persian RAG Benchmark

## Summary
Original Persian QA dataset for RAG evaluation: 24 short documents (16 topical + 8 distractors) and 74 questions (64 answerable with gold answer + supporting span, 10 unanswerable for refusal testing). All text was written originally for this benchmark; no third-party text is included.

## Format
- `data/documents.jsonl`: `{"id", "title", "text"}`
- `data/qa.jsonl`: `{"id", "question", "answer", "doc_id", "span", "answerable"}` — `answer`/`doc_id`/`span` are `null` for unanswerable questions.

## Domains
RAG and retrieval (BM25, hybrid search, chunking), Persian NLP normalization, evaluation metrics, medical AI, statistics, OCR, enterprise chatbots.

## Limitations (honest)
- Small corpus; questions share vocabulary with documents, so lexical retrieval saturates (BM25 Recall@1 = 1.000 measured).
- Gold answers are short phrases; extractive sentence answers score Exact Match 0 by construction — use F1/span-hit.
- Single supporting document per question; no multi-hop questions yet.
- Contributions of harder/paraphrased questions and larger corpora are welcome via PR.

## License
MIT, same as the code. Attribution: AtillAI (atillai.ir).
