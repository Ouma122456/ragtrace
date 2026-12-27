"""Split documents into chunks and record where each chunk came from."""
import hashlib
import json
from pathlib import Path


def chunk_text(text: str, source: str, size: int = 200, overlap: int = 40) -> list[dict]:
    """Cut text into windows of `size` words that share `overlap` words."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        piece = words[start:start + size]
        body = " ".join(piece)
        chunks.append({
            "id": hashlib.sha256(f"{source}:{start}:{body}".encode()).hexdigest()[:12],
            "source": source,
            "start_word": start,
            "end_word": start + len(piece),
            "size": size,
            "overlap": overlap,
            "text": body,
        })
        if start + size >= len(words):
            break
    return chunks


def main() -> None:
    chunks = []
    for path in sorted(Path("data/raw").glob("*.txt")):
        chunks += chunk_text(path.read_text(encoding="utf-8"), path.name)
    with open("data/chunks.jsonl", "w", encoding="utf-8") as out:
        for c in chunks:
            out.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(chunks)} chunks written to data/chunks.jsonl")


if __name__ == "__main__":
    main()
