"""CLI: atillai-ragbench run|search"""
import argparse, json, pathlib
from .bm25 import BM25
from .harness import evaluate, load_dataset
def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="atillai-ragbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--data", default="data"); r.add_argument("--threshold", type=float, default=2.0)
    s = sub.add_parser("search"); s.add_argument("query"); s.add_argument("--data", default="data"); s.add_argument("-k", type=int, default=5)
    a = p.parse_args(argv)
    docs, qa = load_dataset(pathlib.Path(a.data))
    if a.cmd == "run":
        print(json.dumps(evaluate(docs, qa, a.threshold), ensure_ascii=False, indent=2))
    else:
        for doc_id, score in BM25(docs).search(a.query, a.k):
            print(f"{doc_id}\t{score:.3f}")
    return 0
