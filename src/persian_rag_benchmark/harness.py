"""Evaluation harness: BM25 retrieval + extractive sentence answer + refusal."""
import json, pathlib
from .bm25 import BM25
from .metrics import exact_match, ndcg_at_k, recall_at_k, reciprocal_rank, token_f1
from .normalize import tokenize
def load_dataset(data_dir: str | pathlib.Path) -> tuple[list[dict], list[dict]]:
    d = pathlib.Path(data_dir)
    docs = [json.loads(l) for l in (d / "documents.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qa = [json.loads(l) for l in (d / "qa.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return docs, qa
def extract_answer(question: str, doc: dict) -> str:
    """Return the sentence of doc with highest query-token overlap."""
    q = set(tokenize(question))
    sentences = [s.strip() + "." for s in doc["text"].split(". ") if s.strip()]
    return max(sentences, key=lambda s: len(q & set(tokenize(s))))
def evaluate(docs: list[dict], qa: list[dict], threshold: float = 2.0) -> dict:
    """Run the BM25 baseline; return measured metrics (no fabricated numbers)."""
    bm25 = BM25(docs); by_id = {d["id"]: d for d in docs}
    ans = [q for q in qa if q["answerable"]]; ref = [q for q in qa if not q["answerable"]]
    rows = []
    for q in ans:
        ranked = bm25.search(q["question"], k=len(docs))
        ids = [i for i, _ in ranked]; top_id, top_score = ranked[0]
        refused = top_score < threshold
        pred = "" if refused else extract_answer(q["question"], by_id[top_id])
        rows.append({"id": q["id"], "ranked": ids, "gold": q["doc_id"], "cited": None if refused else top_id,
                     "em": exact_match(pred, q["answer"]), "f1": token_f1(pred, q["answer"]),
                     "span_hit": 1.0 if q["span"] and q["span"].rstrip(".") in pred else 0.0})
    refused_ok = sum(1 for q in ref if bm25.search(q["question"], k=1)[0][1] < threshold)
    n = len(rows)
    return {
        "n_documents": len(docs), "n_answerable": n, "n_refusal": len(ref),
        "recall@1": sum(recall_at_k(r["ranked"], r["gold"], 1) for r in rows) / n,
        "recall@3": sum(recall_at_k(r["ranked"], r["gold"], 3) for r in rows) / n,
        "recall@5": sum(recall_at_k(r["ranked"], r["gold"], 5) for r in rows) / n,
        "mrr": sum(reciprocal_rank(r["ranked"], r["gold"]) for r in rows) / n,
        "ndcg@5": sum(ndcg_at_k(r["ranked"], r["gold"], 5) for r in rows) / n,
        "exact_match": sum(r["em"] for r in rows) / n,
        "answer_f1": sum(r["f1"] for r in rows) / n,
        "span_hit": sum(r["span_hit"] for r in rows) / n,
        "citation_accuracy": sum(1.0 for r in rows if r["cited"] == r["gold"]) / n,
        "refusal_accuracy": refused_ok / len(ref) if ref else 0.0,
    }
