"""Answer each question from the top 5 chunks with a local model (Ollama) and score the answers."""
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

MODEL = "qwen2.5:3b"


def normalize(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return [w for w in text.split() if w not in {"a", "an", "the"}]


def f1(prediction: str, answer: str) -> float:
    """Word-overlap F1 between the predicted and the expected answer."""
    p, a = normalize(prediction), normalize(answer)
    common = sum((Counter(p) & Counter(a)).values())
    return 2 * common / (len(p) + len(a)) if common else 0.0


def generate(prompt: str) -> str:
    body = json.dumps({"model": MODEL, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0, "seed": 0}}).encode()
    request = urllib.request.Request("http://localhost:11434/api/generate", body,
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["response"].strip()


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x]


def main() -> None:
    from sentence_transformers import SentenceTransformer

    path = sys.argv[1] if len(sys.argv) > 1 else "data/chunks.jsonl"
    chunks, questions = read_jsonl(path), read_jsonl("data/questions.jsonl")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    c = model.encode([x["text"] for x in chunks], normalize_embeddings=True)
    q = model.encode([x["question"] for x in questions], normalize_embeddings=True)
    out_path = f"data/answers_{Path(path).stem}.jsonl"
    scores = []
    with open(out_path, "w", encoding="utf-8") as out:
        for n, (item, vector) in enumerate(zip(questions, q), 1):
            top = [chunks[i] for i in np.argsort(-(c @ vector))[:5]]
            context = "\n\n".join(x["text"] for x in top)
            prediction = generate(f"Context:\n{context}\n\nQuestion: {item['question']}\n"
                                  "Answer with only a few words, using the context.\nAnswer:")
            scores.append(f1(prediction, item["answer"]))
            out.write(json.dumps({"id": item["id"], "prediction": prediction, "answer": item["answer"],
                                  "f1": scores[-1], "chunk_ids": [x["id"] for x in top]},
                                 ensure_ascii=False) + "\n")
            print(f"{n}/{len(questions)}", end="\r")
    print(f"mean F1: {np.mean(scores):.3f}   saved to {out_path}")


if __name__ == "__main__":
    main()