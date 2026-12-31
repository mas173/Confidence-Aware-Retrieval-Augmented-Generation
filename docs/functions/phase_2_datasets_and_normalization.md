# Phase 2 — Datasets & Normalization (Beginner's Guide)

## What is Phase 2?

Different benchmark datasets store their questions and answers in **different file layouts**:
- **SQuAD 2.0** is one giant nested JSON file (`data -> paragraphs -> qas`).
- **Natural Questions Open (NQ-Open)** is a JSONL file (one JSON object per line) with no context paragraph.

Phase 2 converts both datasets into **one identical shape** (`QuestionRecord`), checks every record for errors, saves them cleanly as `.jsonl` files, and prints a summary report.

Think of it like translating two menus (one written in French, one in Japanese) into the exact same English spreadsheet template before comparing prices.

---

## How the Files Fit Together

```text
Raw SQuAD 2.0 JSON  ──► load_squad_dataset() ──┐
                                               ├──► list[QuestionRecord] ──► validate_records() ──► export_jsonl() ──► data/processed/.../*.jsonl
Raw NQ-Open JSONL   ──► load_nq_dataset()    ──┘                                                                             │
                                                                                                                             ▼
                                                                                                                    dataset_report.py
```

> **Note:** `backend/app/services/data_processing/normalize.py` and `scripts/normalize_datasets.py` currently exist as empty placeholder files in the repository.

---

## 1. Schema: `backend/app/schemas/question.py`

Source: [question.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/schemas/question.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `from pydantic import BaseModel, Field` | Third-party (`pydantic`) | `BaseModel` creates a smart data blueprint that automatically validates types. `Field` lets us add extra rules (like minimum length or default values). |
| `from typing import Literal` | Python built-in | Restricts a string field to only specific allowed values (for example, only `"squad_v2"` or `"nq_open"`). |

### Class: `QuestionRecord(BaseModel)`

Represents **one single question** in our standard normalized format.

| Field | Type | Default | What it represents |
| --- | --- | --- | --- |
| `example_id` | `str` (`min_length=1`) | *(required)* | Unique ID for the question so we can track it across experiments. |
| `dataset` | `Literal["squad_v2", "nq_open"]` | *(required)* | Which benchmark this question came from. |
| `split` | `Literal["train", "validation", "test"]` | *(required)* | Which data split it belongs to (prevents mixing training and test data). |
| `question` | `str` (`min_length=1`) | *(required)* | The question text itself. |
| `context` | `str \| None` | `None` | Supporting paragraph if the dataset gives one (`str` for SQuAD, `None` for NQ-Open). |
| `answers` | `list[str]` | `[]` (`default_factory=list`) | List of accepted answer strings. Empty if unanswerable. |
| `is_answerable` | `bool` | *(required)* | `True` if a valid answer exists, `False` if the question cannot be answered from the evidence. |
| `evidence_ids` | `list[str]` | `[]` (`default_factory=list`) | Optional IDs linking to known supporting passages (filled later if mapped). |
| `source_metadata` | `dict` | `{}` (`default_factory=dict`) | Extra source-specific info (e.g., Wikipedia article title or original line number). |

**Beginner tip — why `Field(default_factory=list)` instead of `= []`?**
In Python, sharing a single mutable list `[]` across objects can cause sneaky bugs. `default_factory=list` tells Pydantic: *"create a brand-new empty list for every single record."*

---

## 2. SQuAD Adapter: `backend/app/services/data_processing/squad_adapter.py`

Source: [squad_adapter.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/data_processing/squad_adapter.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import json` | Python built-in | Reads the raw SQuAD `.json` file into Python dictionaries and lists. |
| `from backend.app.schemas.question import QuestionRecord` | Our project | Wraps every extracted question in the validated standard format. |

### Function: `load_squad_dataset(file_path: str, split: str)`

**What it does:** Reads a SQuAD 2.0 JSON file and flattens its 3 nested layers (`articles → paragraphs → qas`) into a flat list of `QuestionRecord` objects.

#### Parameters

| Parameter | Type | Default | What it represents | Example |
| --- | --- | --- | --- | --- |
| `file_path` | `str` | *(required)* | Path to the raw SQuAD JSON file on disk. | `"data/raw/squad_v2/dev-v2.0.json"` |
| `split` | `str` | *(required)* | Label marking which split these records belong to. | `"validation"` |

**Returns:** `list[QuestionRecord]` — one validated record per question in the file.

#### Code Walkthrough

1. **Open and parse the JSON:**
   ```python
   with open(file_path, "r", encoding="utf-8") as file:
       data = json.load(file)
   ```
   `with open(...)` safely opens the file and guarantees it gets closed automatically when done. `encoding="utf-8"` prevents errors on accented/international characters.

2. **Loop through the three nested levels:**
   ```python
   for article in data["data"]:
       article_title = article.get("title", "")
       for paragraph in article["paragraphs"]:
           context = paragraph["context"]
           for qa in paragraph["qas"]:
               ...
   ```
   Every article has multiple paragraphs; every paragraph shares one `context` text and has multiple question-answer items (`qa`). `.get("title", "")` safely returns `""` if `"title"` is missing.

3. **Clean answer strings & flip `is_impossible`:**
   ```python
   answers=[
       answer["text"].strip()
       for answer in qa.get("answers", [])
       if answer.get("text", "").strip()
   ],
   is_answerable=not qa["is_impossible"],
   ```
   - This **list comprehension** loops through each answer dictionary, strips leading/trailing spaces, and skips blank answers.
   - SQuAD uses `is_impossible: True` for unanswerable questions. Our schema prefers the positive name `is_answerable`, so we negate it with `not`.

4. **Append the `QuestionRecord` and return the list.**

---

## 3. NQ-Open Adapter: `backend/app/services/data_processing/nq_adapter.py`

Source: [nq_adapter.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/data_processing/nq_adapter.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import json` | Python built-in | Parses each individual JSON line using `json.loads(...)`. |
| `from backend.app.schemas.question import QuestionRecord` | Our project | Validates and standardizes every record. |

### Function: `load_nq_dataset(file_path: str, split: str)`

**What it does:** Reads a Natural Questions Open `.jsonl` file **one line at a time** and converts each line into a `QuestionRecord`.

#### Parameters

| Parameter | Type | Default | What it represents | Example |
| --- | --- | --- | --- | --- |
| `file_path` | `str` | *(required)* | Path to the raw NQ-Open `.jsonl` file. | `"data/raw/nq_open/NQ-open.dev.jsonl"` |
| `split` | `str` | *(required)* | Split label stored on every record. | `"validation"` |

**Returns:** `list[QuestionRecord]`.

#### Code Walkthrough

1. **`enumerate(file, start=1)`** gives both the line number (`1, 2, 3...`) and the line text. Because NQ-Open doesn't include its own unique ID field, we use the line number to build `example_id=f"nq_open_{split}_{line_number}"`.
2. **`if not line.strip(): continue`** skips blank lines (like a trailing newline at the end of a file) so `json.loads` doesn't crash.
3. **`data = json.loads(line)`** turns that single JSON line string into a Python dictionary (`loads` = "load string").
4. **Build `answers` cleanly:** converts each answer to `str`, trims whitespace, and drops empty items.
5. **No context available:** sets `context=None` and `evidence_ids=[]` rather than inventing fake IDs. `is_answerable=len(answers) > 0`.
6. **Provenance:** saves `source_metadata={"original_line_number": line_number}` so you can always trace a record back to the raw file.

---

## 4. Validator: `backend/app/services/data_processing/validate.py`

Source: [validate.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/data_processing/validate.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `from backend.app.schemas.question import QuestionRecord` | Our project | Type hint showing `validate_records` expects a list of `QuestionRecord` objects. |

### Function: `validate_records(records: list[QuestionRecord])`

**What it does:** Acts like a quality-control inspector across the **whole list** of records (Pydantic checks *one* record at a time, whereas this function catches cross-record bugs like duplicate IDs or logical contradictions).

#### Parameters

| Parameter | Type | Default | What it represents |
| --- | --- | --- | --- |
| `records` | `list[QuestionRecord]` | *(required)* | All normalized question records to verify together. |

**Returns:** A summary dictionary when valid:
```python
{
    "total_records": len(records),
    "unique_ids": len(seen_ids),
    "validation_status": "passed"
}
```
**Raises:** `ValueError` listing up to the first 20 problems if any check fails.

#### Code Walkthrough

1. **`errors = []` and `seen_ids = set()`** — collects *all* errors before failing (much nicer than crashing on the first one!) and uses a Python `set` for instant duplicate-ID lookup.
2. For each record, checks 4 rules:
   - **Duplicate ID:** if `record.example_id in seen_ids`, append an error; otherwise add it to `seen_ids`.
   - **Blank question:** `not record.question.strip()` catches questions containing only spaces (like `"   "`).
   - **Allowed split:** must be `"train"`, `"validation"`, or `"test"`.
   - **Logical consistency:** a record marked `is_answerable=True` must have at least one answer.
3. If `errors` is non-empty, joins up to 20 messages (`errors[:20]`) and raises `ValueError`.

---

## 5. Exporter: `backend/app/services/data_processing/export_jsonl.py`

Source: [export_jsonl.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/data_processing/export_jsonl.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import json` | Python built-in | Converts each record dict into a JSON text line via `json.dump(...)`. |
| `from pathlib import Path` | Python built-in | Makes it easy to create missing parent folders before writing. |
| `from backend.app.schemas.question import QuestionRecord` | Our project | Type hint for the records being exported. |

### Function: `export_jsonl(records: list[QuestionRecord], output_path: str)`

**What it does:** Saves a list of `QuestionRecord` objects to a `.jsonl` file (one JSON object per line).

#### Parameters

| Parameter | Type | Default | What it represents | Example |
| --- | --- | --- | --- | --- |
| `records` | `list[QuestionRecord]` | *(required)* | Validated records to save. | `[QuestionRecord(...), ...]` |
| `output_path` | `str` | *(required)* | Destination file path. | `"data/processed/squad_v2/validation.jsonl"` |

**Returns:** `None` (writes the file and prints a confirmation count).

#### Code Walkthrough

1. `path = Path(output_path)` and `path.parent.mkdir(parents=True, exist_ok=True)` guarantee the folder (e.g., `data/processed/squad_v2/`) exists before writing.
2. `with path.open("w", encoding="utf-8") as file:` opens the file in write mode (`"w"`).
3. `record.model_dump()` converts each Pydantic object into a plain Python dictionary so `json.dump` can serialize it.
4. `ensure_ascii=False` preserves real Unicode letters (like `é`, `π`, `—`) instead of turning them into `\u00e9`.
5. `file.write("\n")` puts each JSON record on its own line — that is what makes it **JSONL** (JSON Lines), which is easy to stream even when files are hundreds of megabytes.

---

## 6. Dataset Report Script: `scripts/dataset_report.py`

Source: [dataset_report.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/scripts/dataset_report.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import json` | Python built-in | Parses each line of the processed `.jsonl` files. |
| `from pathlib import Path` | Python built-in | Imported for path handling (currently `open()` uses string paths from `FILES`). |
| `from collections import Counter` | Python built-in | Counts how many times each `example_id` appears, making duplicate detection a 3-line expression. |

### Function: `analyze_dataset(name, file_path)`

**What it does:** Reads one processed `.jsonl` file and prints a health/statistics summary (total records, answerable vs unanswerable counts, duplicate IDs, empty questions, and average question/answer word counts).

#### Parameters

| Parameter | Type | Default | What it represents | Example |
| --- | --- | --- | --- | --- |
| `name` | `str` | *(required)* | Friendly display title printed in the banner. | `"SQuAD Validation"` |
| `file_path` | `str` | *(required)* | Path to the processed JSONL file to inspect. | `"data/processed/squad_v2/validation.jsonl"` |

**Returns:** `None` (prints the report to the terminal).

#### Code Walkthrough

1. Reads every non-empty line with `json.loads(line)` into `records`.
2. `answerable = sum(r["is_answerable"] for r in records)` — in Python, `True` counts as `1` and `False` counts as `0`, so summing booleans counts how many are `True`!
3. `question_lengths = [len(r["question"].split()) for r in records]` splits each question on spaces to count words.
4. `answer_lengths` uses a **nested comprehension** (loop over records, then loop over each answer inside that record).
5. `Counter(ids)` counts occurrences of every ID; `sum(count - 1 for count in Counter(ids).values() if count > 1)` counts how many *extra* duplicates exist (0 means all IDs are unique).
6. Uses `... if total else 0` to guard against **division by zero** if a file happens to be empty.
7. `if __name__ == "__main__":` means the loop over `FILES` only runs when you execute the script directly (`python scripts/dataset_report.py`), not if another file imports `analyze_dataset`.

---

## Tests Covering Phase 2

See [test_normalization.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/test_normalization.py):
- `test_load_squad_dataset`: verifies answerable/unanswerable parsing, trimming, and metadata.
- `test_load_nq_dataset`: verifies blank lines are skipped, line-based IDs work, and `context` stays `None`.
- `test_validate_records_passes` & `test_validate_records_catches_errors`: verifies passing case and duplicate ID, empty question, and missing-answer failures.
- `test_export_jsonl_roundtrip`: writes JSONL into a nested temp folder, reads it back into `QuestionRecord`, and confirms nothing changed.
