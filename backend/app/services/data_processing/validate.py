
from backend.app.schemas.question import QuestionRecord


def validate_records(records: list[QuestionRecord]):
    errors = []
    seen_ids = set()

    for index, record in enumerate(records):
        # Check duplicate IDs
        if record.example_id in seen_ids:
            errors.append(
                f"Duplicate ID at record {index}: {record.example_id}"
            )
        else:
            seen_ids.add(record.example_id)

        # Check question
        if not record.question.strip():
            errors.append(
                f"Empty question at record {index}"
            )

        # Check split
        if record.split not in {"train", "validation", "test"}:
            errors.append(
                f"Invalid split at record {index}"
            )

        # Check answerability consistency
        if record.is_answerable and not record.answers:
            errors.append(
                f"Answerable record has no answers: {record.example_id}"
            )

    if errors:
        raise ValueError(
            "Dataset validation failed:\n" + "\n".join(errors[:20])
        )

    return {
        "total_records": len(records),
        "unique_ids": len(seen_ids),
        "validation_status": "passed"
    }
