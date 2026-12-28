"""Add copies of evidence chunks with the answer swapped, or compare answers (argument: compare)."""
import json
import random
import re
import sys
from pathlib import Path

from ragtrace.answer import normalize, read_jsonl


def add_contradictions(chunks: list[dict], questions: list[dict], seed: int = 0):
    """For each question whose answer appears in a gold chunk, add a copy stating another answer."""
    rng = random.Random(seed)
    pool = [q["answer"] for q in questions if q["answer"].lower() not in {"yes", "no"}]
    copies, fakes = [], {}
    for q in questions:
        answer = q["answer"]
        if answer.lower() in {"yes", "no"} or len(answer) < 3:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(answer)}(?!\w)", re.IGNORECASE)
        options = [a for a in pool if a.lower() != answer.lower()
                   and a[0].isdigit() == answer[0].isdigit()]
        if not options:
            continue
        fake = rng.choice(options)
        for c in chunks:
            if c["source"] in q["gold_docs"] and pattern.search(c["text"]):
                copies.append({**c, "id": f"{c['id']}-fake-{q['id']}", "source": "fake_" + c["source"],
                               "copy_of": c["source"], "error": "contradiction",
                               "text": pattern.sub(lambda _: fake, c["text"])})
                fakes[q["id"]] = fake
    return chunks + copies, fakes


def replace_originals(chunks: list[dict]) -> list[dict]:
    """Drop every original chunk that has a false copy."""
    replaced = {c["id"].split("-fake-")[0] for c in chunks if "-fake-" in c["id"]}
    return [c for c in chunks if c["id"] not in replaced]


def says(prediction: str, phrase: str) -> bool:
    return f" {' '.join(normalize(phrase))} " in f" {' '.join(normalize(prediction))} "


def compare() -> None:
    fakes = json.loads(Path("data/fakes.json").read_text(encoding="utf-8"))
    for name in ("chunks", "chunks_contra", "chunks_replace"):
        if not Path(f"data/answers_{name}.jsonl").exists():
            continue
        rows = [r for r in read_jsonl(f"data/answers_{name}.jsonl") if r["id"] in fakes]
        mean = sum(r["f1"] for r in rows) / len(rows)
        fooled = sum(says(r["prediction"], fakes[r["id"]]) for r in rows)
        print(f"{name}: {len(rows)} affected questions, F1 {mean:.3f}, gave the fake answer {fooled}")


def main() -> None:
    if sys.argv[1:] == ["compare"]:
        return compare()
    result, fakes = add_contradictions(read_jsonl("data/chunks.jsonl"), read_jsonl("data/questions.jsonl"))
    name = "chunks_contra"
    if sys.argv[1:] == ["replace"]:
        name, result = "chunks_replace", replace_originals(result)
    with open(f"data/{name}.jsonl", "w", encoding="utf-8") as out:
        for c in result:
            out.write(json.dumps(c, ensure_ascii=False) + "\n")
    Path("data/fakes.json").write_text(json.dumps(fakes, ensure_ascii=False), encoding="utf-8")
    print(f"contradictions added for {len(fakes)} questions")


if __name__ == "__main__":
    main()