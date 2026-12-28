"""Embed chunks, retrieve the top k for each question, and report recall@k."""
import json
import sys
from pathlib import Path

import numpy as np


def top_docs(scores, sources: list[str], k: int) -> list[str]:
    """Return the k best distinct documents, best first."""
    found = []
    for i in np.argsort(-scores):
        if sources[i] not in found:
            found.append(sources[i])
        if len(found) == k:
            break
    return found


def recall(found: list[str], gold: list[str]) -> float:
    return len(set(found) & set(gold)) / len(gold)


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line]


def main() -> None:
    from sentence_transformers import SentenceTransformer

    chunks = read_jsonl(sys.argv[1] if len(sys.argv) > 1 else "data/chunks.jsonl")
    questions = read_jsonl("data/questions.jsonl")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    c = model.encode([x["text"] for x in chunks], normalize_embeddings=True, show_progress_bar=True)
    q = model.encode([x["question"] for x in questions], normalize_embeddings=True)
    sources = [x["source"] for x in chunks]
    origin = {x["source"]: x.get("copy_of", x["source"]) for x in chunks}
    for k in (2, 5, 10):
        values = [recall([origin[d] for d in top_docs(c @ v, sources, k)], item["gold_docs"])
                  for v, item in zip(q, questions)]
        print(f"recall@{k}: {np.mean(values):.3f}")


if __name__ == "__main__":
    main()