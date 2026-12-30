
import json
from pathlib import Path
from collections import Counter


FILES = {
    "SQuAD Train": "data/processed/squad_v2/train.jsonl",
    "SQuAD Validation": "data/processed/squad_v2/validation.jsonl",
    "NQ-Open Train": "data/processed/nq_open/train.jsonl",
    "NQ-Open Validation": "data/processed/nq_open/validation.jsonl",
}


def analyze_dataset(name, file_path):
    records = []

    with open(file_path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    total = len(records)
    ids = [r["example_id"] for r in records]

    answerable = sum(r["is_answerable"] for r in records)
    unanswerable = total - answerable

    question_lengths = [
        len(r["question"].split()) for r in records
    ]

    answer_lengths = [
        len(answer.split())
        for r in records
        for answer in r["answers"]
    ]

    duplicates = sum(
        count - 1
        for count in Counter(ids).values()
        if count > 1
    )

    empty_questions = sum(
        not r["question"].strip() for r in records
    )

    print(f"\n{'=' * 45}")
    print(name)
    print(f"{'=' * 45}")
    print("Total records:", total)
    print("Answerable:", answerable)
    print("Unanswerable:", unanswerable)
    print("Duplicate IDs:", duplicates)
    print("Empty questions:", empty_questions)

    print(
        "Average question length:",
        round(sum(question_lengths) / total, 2) if total else 0
    )

    print(
        "Average answer length:",
        round(sum(answer_lengths) / len(answer_lengths), 2)
        if answer_lengths else 0
    )


if __name__ == "__main__":
    for name, path in FILES.items():
        analyze_dataset(name, path)
