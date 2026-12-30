
# Dataset Normalization Documentation

## 1. Overview

This document describes the dataset processing and
normalization pipeline implemented for the
Confidence-Aware RAG project.

The system uses two datasets:

1. SQuAD 2.0
2. Natural Questions Open (NQ-Open)

Both datasets have different original structures.
The purpose of normalization is to convert them
into a common format.

## 2. Project Directory Structure

data/
├── raw/
│   ├── squad_v2/
│   │   ├── train-v2.0.json
│   │   └── dev-v2.0.json
│   └── nq_open/
│       ├── NQ-open.train.jsonl
│       └── NQ-open.dev.jsonl
│
└── processed/
    ├── squad_v2/
    │   ├── train.jsonl
    │   └── validation.jsonl
    └── nq_open/
        ├── train.jsonl
        └── validation.jsonl

## 3. Original Dataset Formats

### SQuAD 2.0

Format: JSON

Important fields:
- id
- question
- answers
- is_impossible
- context (stored in the parent paragraph)

The is_impossible field determines whether
a question is answerable.

### NQ-Open

Format: JSONL

Important fields:
- question
- answer

NQ-Open records in our downloaded files do not
contain the same paragraph context as SQuAD.

A generated identifier is assigned using the
original dataset split and line number.

## 4. Common Question Schema

All normalized records follow this structure:

{
    "example_id": "source-specific-id",
    "dataset": "squad_v2",
    "split": "train",
    "question": "Who wrote this?",
    "context": "Supporting paragraph if available",
    "answers": ["Expected answer"],
    "is_answerable": true,
    "evidence_ids": [],
    "source_metadata": {}
}

The structure is validated using Pydantic.

## 5. Implemented Processing Components

### question.py

Defines the QuestionRecord Pydantic model.

It ensures that records follow a common structure
and validates their field types and constraints.

### squad_adapter.py

Responsibilities:
- Read SQuAD JSON files.
- Extract article titles.
- Extract paragraph contexts.
- Extract questions and answer texts.
- Preserve original question IDs.
- Convert is_impossible into is_answerable.

### nq_adapter.py

Responsibilities:
- Read NQ-Open JSONL files.
- Extract questions.
- Extract answer annotations.
- Generate stable IDs from split and line number.
- Preserve original line number as metadata.
- Represent unavailable context as None.

### validate.py

Responsibilities:
- Check duplicate IDs.
- Check empty questions.
- Check answerability consistency.
- Validate record structures.

### export_jsonl.py

Responsibilities:
- Create output directories.
- Serialize normalized records.
- Export one JSON object per line.

### dataset_report.py

Generates dataset statistics, including:
- Total records.
- Answerable and unanswerable records.
- Duplicate IDs.
- Empty questions.
- Average question length.
- Average answer length.

## 6. Dataset Processing Results

### SQuAD 2.0

Training:

Total records: 130,319
Answerable: 86,821
Unanswerable: 43,498

Validation:

Total records: 11,873
Answerable: 5,928
Unanswerable: 5,945

### NQ-Open

Training:

Total records: 87,925
Answerable: 87,925
Unanswerable: 0

Validation:

Total records: 3,610
Answerable: 3,610
Unanswerable: 0

## 7. Combined Dataset Statistics

Total training records: 218,244
Total validation records: 15,483

Total records: 233,727

Total answerable records: 184,284
Total unanswerable records: 49,443

Note:
NQ-Open's answer annotations do not guarantee
that the retrieval corpus contains sufficient
supporting evidence.

## 8. Validation Results

All four dataset files were successfully processed.

| Dataset | Split | Records | Duplicate IDs |
|---|---|---:|---:|
| SQuAD 2.0 | Train | 130,319 | 0 |
| SQuAD 2.0 | Validation | 11,873 | 0 |
| NQ-Open | Train | 87,925 | 0 |
| NQ-Open | Validation | 3,610 | 0 |

All records passed the implemented validation checks.

No duplicate IDs or empty questions were reported.

## 9. Important Limitations

1. SQuAD provides paragraph contexts.
2. NQ-Open does not provide a complete passage corpus.
3. NQ-Open requires a separately documented
   retrieval corpus.
4. Evidence IDs have not yet been mapped.
5. Retrieval leakage prevention is not yet implemented.
6. A final test set has not yet been established.
7. Source license and version verification
   must be completed separately.

## 10. Conclusion

The initial dataset normalization pipeline is complete.

Both datasets have been converted into a common
JSONL structure.

The normalized data is ready for the next stage
of document processing, subject to the remaining
corpus construction and research documentation tasks.
