"""Run the BM25 baseline and print measured metrics."""
import json, pathlib
from persian_rag_benchmark import evaluate, load_dataset
docs, qa = load_dataset(pathlib.Path(__file__).resolve().parents[1] / "data")
print(json.dumps(evaluate(docs, qa), ensure_ascii=False, indent=2))
