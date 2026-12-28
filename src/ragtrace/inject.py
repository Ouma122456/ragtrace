"""Add labelled near-duplicates: copy some chunks under a new source, dropping a few words."""
import json
import random
import sys
from pathlib import Path


def add_duplicates(chunks: list[dict], rate: float = 0.3, drop: float = 0.05, seed: int = 0) -> list[dict]:
    """Return the chunks plus noisy copies of a `rate` share of documents."""
    rng = random.Random(seed)
    sources = sorted({c["source"] for c in chunks})
    chosen = set(rng.sample(sources, round(len(sources) * rate)))
    copies = []
    for c in chunks:
        if c["source"] in chosen:
            words = [w for w in c["text"].split() if rng.random() >= drop]
            copies.append({**c, "id": c["id"] + "-dup", "source": "dup_" + c["source"],
                           "copy_of": c["source"], "error": "duplicate", "text": " ".join(words)})
    return chunks + copies


def main() -> None:
    lines = Path("data/chunks.jsonl").read_text(encoding="utf-8").split("\n")
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    result = add_duplicates([json.loads(x) for x in lines if x], seed=seed)
    with open("data/chunks_dup.jsonl", "w", encoding="utf-8") as out:
        for c in result:
            out.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{sum('copy_of' in c for c in result)} duplicate chunks added")


if __name__ == "__main__":
    main()