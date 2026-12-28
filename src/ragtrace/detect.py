"""Flag near-duplicate chunk pairs by embedding similarity and score against the labels."""
import json
from pathlib import Path

import numpy as np


def true_pairs(chunks: list[dict]) -> set[tuple[int, int]]:
    """Index pairs (original, copy) according to the injection labels."""
    by_id = {c["id"]: i for i, c in enumerate(chunks)}
    return {(by_id[c["id"].removesuffix("-dup")], i)
            for i, c in enumerate(chunks) if "copy_of" in c}


def flagged_pairs(vectors, sources: list[str], threshold: float) -> set[tuple[int, int]]:
    """Pairs from different sources whose cosine similarity reaches the threshold."""
    rows, cols = np.where(np.triu(vectors @ vectors.T, k=1) >= threshold)
    return {(int(i), int(j)) for i, j in zip(rows, cols) if sources[i] != sources[j]}


def score(flagged: set, truth: set) -> tuple[float, float]:
    hits = len(flagged & truth)
    return (hits / len(flagged) if flagged else 0.0), (hits / len(truth) if truth else 0.0)


def main() -> None:
    from sentence_transformers import SentenceTransformer

    lines = Path("data/chunks_dup.jsonl").read_text(encoding="utf-8").split("\n")
    chunks = [json.loads(x) for x in lines if x]
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    sources = [c["source"] for c in chunks]
    truth = true_pairs(chunks)
    for threshold in (0.80, 0.85, 0.90, 0.95, 0.98):
        precision, recall = score(flagged_pairs(vectors, sources, threshold), truth)
        print(f"threshold {threshold:.2f}: precision {precision:.3f}  recall {recall:.3f}")


if __name__ == "__main__":
    main()