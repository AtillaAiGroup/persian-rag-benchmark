"""Retrieval and answer metrics."""
import math
from collections import Counter
from .normalize import tokenize
def recall_at_k(ranked: list[str], gold: str, k: int) -> float:
    return 1.0 if gold in ranked[:k] else 0.0
def reciprocal_rank(ranked: list[str], gold: str) -> float:
    return 1.0 / (ranked.index(gold) + 1) if gold in ranked else 0.0
def ndcg_at_k(ranked: list[str], gold: str, k: int) -> float:
    if gold not in ranked[:k]: return 0.0
    return 1.0 / math.log2(ranked.index(gold) + 2)
def exact_match(pred: str, gold: str) -> float:
    return 1.0 if tokenize(pred) == tokenize(gold) else 0.0
def token_f1(pred: str, gold: str) -> float:
    p, g = Counter(tokenize(pred)), Counter(tokenize(gold))
    common = sum((p & g).values())
    if not common: return 0.0
    prec, rec = common / sum(p.values()), common / sum(g.values())
    return 2 * prec * rec / (prec + rec)
