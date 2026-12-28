"""Remove near-duplicates: keep one chunk of each similar group, chosen without using the labels."""
import json
import random
from pathlib import Path

import numpy as np


def deduplicate(vectors, sources: list[str], threshold: float, seed: int = 0) -> list[int]:
    """Visit chunks in random order and keep those not too similar to a kept one."""
    order = list(range(len(sources)))
    random.Random(seed).shuffle(order)
    kept = []
    for i in order:
        close = np.where(vectors[kept] @ vectors[i] >= threshold)[0] if kept else []
        if all(sources[kept[j]] == sources[i] for j in close):
            kept.append(i)
    return sorted(kept)


def main() -> None:
    from sentence_transformers import SentenceTransformer

    lines = Path("data/chunks_dup.jsonl").read_text(encoding="utf-8").split("\n")
    chunks = [json.loads(x) for x in lines if x]
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    kept = deduplicate(vectors, [c["source"] for c in chunks], threshold=0.95)
    with open("data/chunks_fixed.jsonl", "w", encoding="utf-8") as out:
        for i in kept:
            out.write(json.dumps(chunks[i], ensure_ascii=False) + "\n")
    print(f"removed {len(chunks) - len(kept)} chunks")


if __name__ == "__main__":
    main()