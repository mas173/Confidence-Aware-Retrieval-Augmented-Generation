
import json
from pathlib import Path

from backend.app.schemas.question import QuestionRecord


def export_jsonl(
    records: list[QuestionRecord],
    output_path: str
):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            json.dump(
                record.model_dump(),
                file,
                ensure_ascii=False
            )
            file.write("\n")

    print(f"Exported {len(records)} records to {path}")
