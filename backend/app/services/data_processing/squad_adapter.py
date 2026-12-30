
import json

from backend.app.schemas.question import QuestionRecord


def load_squad_dataset(file_path: str, split: str):
    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    for article in data["data"]:
        article_title = article.get("title", "")

        for paragraph in article["paragraphs"]:
            context = paragraph["context"]

            for qa in paragraph["qas"]:
                record = QuestionRecord(
                    example_id=qa["id"],
                    dataset="squad_v2",
                    split=split,
                    question=qa["question"].strip(),
                    context=context,
                    answers=[
                        answer["text"].strip()
                        for answer in qa.get("answers", [])
                        if answer.get("text", "").strip()
                    ],
                    is_answerable=not qa["is_impossible"],
                    evidence_ids=[],
                    source_metadata={
                        "article_title": article_title
                    }
                )

                records.append(record)

    return records
