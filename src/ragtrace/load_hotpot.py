"""Download a small slice of HotpotQA: documents to data/raw, questions to data/questions.jsonl."""
import hashlib
import json
from pathlib import Path


def convert(records, raw_dir: Path, questions_path: Path) -> int:
    """Write one .txt file per paragraph and one JSON line per question."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    docs = set()
    with open(questions_path, "w", encoding="utf-8") as out:
        for r in records:
            names = {}
            for title, sentences in zip(r["context"]["title"], r["context"]["sentences"]):
                name = hashlib.sha256(title.encode()).hexdigest()[:12] + ".txt"
                names[title] = name
                (raw_dir / name).write_text(f"{title}. {''.join(sentences)}", encoding="utf-8")
                docs.add(name)
            gold = sorted({names[t] for t in r["supporting_facts"]["title"] if t in names})
            row = {"id": r["id"], "question": r["question"], "answer": r["answer"], "gold_docs": gold}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(docs)


def main() -> None:
    from datasets import load_dataset

    data = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    n = convert(data.select(range(100)), Path("data/raw"), Path("data/questions.jsonl"))
    print(f"100 questions, {n} documents")


if __name__ == "__main__":
    main()