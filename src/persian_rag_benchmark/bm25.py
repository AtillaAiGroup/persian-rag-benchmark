"""BM25 retrieval implemented from scratch."""
import math
from collections import Counter
from .normalize import tokenize
class BM25:
    """Okapi BM25 over a fixed document collection."""
    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tokens = [tokenize(d["title"] + " " + d["text"]) for d in docs]
        self.tf = [Counter(t) for t in self.tokens]
        self.avgdl = sum(len(t) for t in self.tokens) / max(1, len(self.tokens))
        df: Counter = Counter()
        for t in self.tokens: df.update(set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    def score(self, query: str, idx: int) -> float:
        dl = len(self.tokens[idx]) or 1
        total = 0.0
        for w in tokenize(query):
            f = self.tf[idx].get(w, 0)
            if f:
                total += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return total
    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        ranked = sorted(((self.docs[i]["id"], self.score(query, i)) for i in range(len(self.docs))),
                        key=lambda x: -x[1])
        return ranked[:k]
