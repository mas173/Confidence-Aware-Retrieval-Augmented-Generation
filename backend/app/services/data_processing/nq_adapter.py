
import json

from backend.app.schemas.question import QuestionRecord


def load_nq_dataset(file_path: str, split: str):
    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            data = json.loads(line)

            answers = [
                str(answer).strip()
                for answer in data.get("answer", [])
                if str(answer).strip()
            ]

            record = QuestionRecord(
                example_id=f"nq_open_{split}_{line_number}",
                dataset="nq_open",
                split=split,
                question=data["question"].strip(),
                context=None,
                answers=answers,
                is_answerable=len(answers) > 0,
                evidence_ids=[],
                source_metadata={
                    "original_line_number": line_number
                }
            )

            records.append(record)

    return records
