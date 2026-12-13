from conftest import DATA
from persian_rag_benchmark import BM25, evaluate, load_dataset, normalize, tokenize
from persian_rag_benchmark.metrics import exact_match, ndcg_at_k, recall_at_k, reciprocal_rank, token_f1
def test_dataset_shape():
    docs, qa = load_dataset(DATA)
    assert len(docs) >= 15 and sum(q["answerable"] for q in qa) >= 60
    ids = {d["id"] for d in docs}
    for q in qa:
        if q["answerable"]:
            assert q["doc_id"] in ids and q["answer"] and q["span"]
            doc = next(d for d in docs if d["id"] == q["doc_id"])
            assert q["span"].rstrip(".") in doc["text"]
        else:
            assert q["answer"] is None
def test_normalize_arabic_letters_and_digits():
    assert normalize("يك 123") == "یک ۱۲۳"
def test_tokenize_zwnj_parts():
    toks = tokenize("می‌شود")
    assert "می‌شود" in toks and "می" in toks and "شود" in toks
def test_bm25_ranks_relevant_first():
    docs, _ = load_dataset(DATA)
    top = BM25(docs).search("پارامتر k1 در BM25 چه چیزی را کنترل می‌کند؟", k=1)
    assert top[0][0] == "d04" and top[0][1] > 0
def test_metrics_known_values():
    ranked = ["a", "b", "c"]
    assert recall_at_k(ranked, "b", 1) == 0.0 and recall_at_k(ranked, "b", 3) == 1.0
    assert reciprocal_rank(ranked, "b") == 0.5
    assert 0 < ndcg_at_k(ranked, "b", 3) < 1
    assert exact_match("اسناد مرتبط", "اسناد مرتبط") == 1.0
    assert token_f1("اسناد مرتبط", "اسناد") > 0
def test_evaluate_reproducible_and_bounded():
    docs, qa = load_dataset(DATA)
    m1, m2 = evaluate(docs, qa), evaluate(docs, qa)
    assert m1 == m2
    for k, v in m1.items():
        if not k.startswith("n_"): assert 0.0 <= v <= 1.0
def test_cli_run(capsys):
    from persian_rag_benchmark.cli import main
    assert main(["run", "--data", str(DATA)]) == 0
    assert "recall@1" in capsys.readouterr().out
