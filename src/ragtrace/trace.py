"""For answers that repeat a planted fake, remove one chunk at a time to find the cause."""
import json
from pathlib import Path

from ragtrace.answer import generate, read_jsonl
from ragtrace.contradict import says


def prompt_for(question: str, texts: list[str]) -> str:
    context = "\n\n".join(texts)
    return (f"Context:\n{context}\n\nQuestion: {question}\n"
            "Answer with only a few words, using the context.\nAnswer:")


def culprits(question: str, texts: list[str], fake: str, ask=generate) -> list[int]:
    """Positions of the chunks whose removal makes the fake answer disappear."""
    return [i for i in range(len(texts))
            if not says(ask(prompt_for(question, texts[:i] + texts[i + 1:])), fake)]


def main() -> None:
    chunks = {c["id"]: c for c in read_jsonl("data/chunks_replace.jsonl")}
    questions = {q["id"]: q["question"] for q in read_jsonl("data/questions.jsonl")}
    fakes = json.loads(Path("data/fakes.json").read_text(encoding="utf-8"))
    rows = [r for r in read_jsonl("data/answers_chunks_replace.jsonl")
            if r["id"] in fakes and says(r["prediction"], fakes[r["id"]])]
    found = correct = matched = 0
    for n, r in enumerate(rows, 1):
        top = [chunks[i] for i in r["chunk_ids"]]
        fake = fakes[r["id"]]
        bad = {i for i, c in enumerate(top) if c.get("error") == "contradiction" and says(c["text"], fake)}
        hits = culprits(questions[r["id"]], [c["text"] for c in top], fake)
        found += bool(hits)
        correct += bool(hits) and set(hits) <= bad
        # Baseline without any model call: blame the first chunk that contains the answer.
        first = next((i for i, c in enumerate(top) if says(c["text"], fake)), None)
        matched += first in bad
        print(f"{n}/{len(rows)}: removal blames {hits}, planted {sorted(bad)}")
    print(f"cases {len(rows)}, a single removal worked {found}, "
          f"blamed only planted chunks {correct}, text-match baseline {matched}")


if __name__ == "__main__":
    main()