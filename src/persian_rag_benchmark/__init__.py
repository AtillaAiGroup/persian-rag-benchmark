"""Persian RAG evaluation benchmark by AtillAI."""
from .bm25 import BM25
from .harness import evaluate, load_dataset
from .normalize import normalize, tokenize
__all__ = ["BM25", "evaluate", "load_dataset", "normalize", "tokenize"]
__version__ = "0.1.0"
