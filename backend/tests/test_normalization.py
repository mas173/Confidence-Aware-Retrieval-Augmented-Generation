import json
import pytest

from backend.app.schemas.question import QuestionRecord
from backend.app.services.data_processing.squad_adapter import load_squad_dataset
from backend.app.services.data_processing.nq_adapter import load_nq_dataset
from backend.app.services.data_processing.validate import validate_records
from backend.app.services.data_processing.export_jsonl import export_jsonl


def test_load_squad_dataset(tmp_path):

    payload = {
        "data": [
            {
                "title": "Python",
                "paragraphs": [
                    {
                        "context": "Python was created by Guido van Rossum.",
                        "qas": [
                            {
                                "id": "squad_1",
                                "question": "  Who created Python?  ",
                                "answers": [{"text": " Guido van Rossum "}],
                                "is_impossible": False,
                            },
                            {
                                "id": "squad_2",
                                "question": "When was Mars colonized?",
                                "answers": [],
                                "is_impossible": True,
                            },
                        ],
                    }
                ],
            }
        ]
    }

    path = tmp_path / "squad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    records = load_squad_dataset(str(path), "validation")

    assert len(records) == 2
    assert records[0].example_id == "squad_1"
    assert records[0].question == "Who created Python?"
    assert records[0].answers == ["Guido van Rossum"]
    assert records[0].is_answerable is True
    assert records[0].source_metadata == {"article_title": "Python"}

    assert records[1].example_id == "squad_2"
    assert records[1].answers == []
    assert records[1].is_answerable is False


def test_load_nq_dataset(tmp_path):

    lines = [
        json.dumps({"question": " Who wrote Hamlet? ", "answer": ["William Shakespeare", "  "]}),
        "",
        json.dumps({"question": "Unanswered question?", "answer": []}),
    ]

    path = tmp_path / "nq.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")

    records = load_nq_dataset(str(path), "train")

    assert len(records) == 2
    assert records[0].example_id == "nq_open_train_1"
    assert records[0].question == "Who wrote Hamlet?"
    assert records[0].answers == ["William Shakespeare"]
    assert records[0].is_answerable is True
    assert records[0].context is None

    assert records[1].example_id == "nq_open_train_3"
    assert records[1].answers == []
    assert records[1].is_answerable is False


def test_validate_records_passes():

    records = [
        QuestionRecord(
            example_id="id_1",
            dataset="squad_v2",
            split="validation",
            question="What is RAG?",
            context="RAG stands for Retrieval-Augmented Generation.",
            answers=["Retrieval-Augmented Generation"],
            is_answerable=True,
        ),
        QuestionRecord(
            example_id="id_2",
            dataset="squad_v2",
            split="validation",
            question="What is not in the context?",
            context="Some unrelated context.",
            answers=[],
            is_answerable=False,
        ),
    ]

    result = validate_records(records)

    assert result == {
        "total_records": 2,
        "unique_ids": 2,
        "validation_status": "passed",
    }


def test_validate_records_catches_errors():

    base = dict(
        dataset="squad_v2",
        split="validation",
        question="Valid?",
        context="ctx",
        answers=["yes"],
        is_answerable=True,
    )

    with pytest.raises(ValueError, match="Duplicate ID"):
        validate_records([
            QuestionRecord(example_id="dup", **base),
            QuestionRecord(example_id="dup", **base),
        ])

    with pytest.raises(ValueError, match="Empty question"):
        validate_records([
            QuestionRecord(example_id="empty_q", **{**base, "question": "   "}),
        ])

    with pytest.raises(ValueError, match="Answerable record has no answers"):
        validate_records([
            QuestionRecord(example_id="no_ans", **{**base, "answers": []}),
        ])


def test_export_jsonl_roundtrip(tmp_path):

    records = [
        QuestionRecord(
            example_id="ex_1",
            dataset="nq_open",
            split="validation",
            question="Capital of France?",
            context=None,
            answers=["Paris"],
            is_answerable=True,
            source_metadata={"line": 1},
        )
    ]

    output_path = tmp_path / "nested" / "out.jsonl"
    export_jsonl(records, str(output_path))

    loaded = [
        QuestionRecord(**json.loads(line))
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert loaded == records
