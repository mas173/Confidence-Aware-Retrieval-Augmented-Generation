
# Dataset Sources and Provenance

## 1. Project Information

Project: Confidence-Aware Retrieval-Augmented Generation (RAG)

Purpose:
To compare Traditional RAG, Similarity-Threshold RAG,
and Confidence-Aware RAG using established question-answering
benchmarks.

## 2. SQuAD 2.0

Dataset Name: Stanford Question Answering Dataset 2.0

Official Source:
https://rajpurkar.github.io/SQuAD-explorer/

Original Files:
- train-v2.0.json
- dev-v2.0.json

Storage Location:
data/raw/squad_v2/

Format:
JSON

Training Records: 130,319
Validation Records: 11,873

Dataset Characteristics:
- Contains questions and Wikipedia paragraph contexts.
- Contains answerable questions.
- Contains unanswerable questions.
- Provides answer text and answer positions.
- Uses is_impossible to identify unanswerable questions.

License:
Verify the applicable license and terms from the
official dataset distribution before publication.

## 3. Natural Questions Open (NQ-Open)

Dataset Name: Natural Questions Open

Official Repository:
https://github.com/google-research-datasets/natural-questions

Original Files:
- NQ-open.train.jsonl
- NQ-open.dev.jsonl

Storage Location:
data/raw/nq_open/

Format:
JSONL

Training Records: 87,925
Validation Records: 3,610

Dataset Characteristics:
- Contains naturally occurring questions.
- Contains short answer annotations.
- Does not provide a complete retrieval passage corpus.
- Requires a separately documented knowledge corpus
  for retrieval experiments.

License:
Verify the applicable license and terms from the
official repository and dataset distribution before
redistribution or publication.

## 4. Download and Version Information

Record the following for each downloaded dataset:

| Property | Value |
|---|---|
| Dataset version | Record verified version |
| Download date | 2026-12-30 |
| Source URL | Official source listed above |
| Original filename | Preserve exact filename |
| SHA-256 checksum | Generate using checksum script |
| License | Verify official terms |

Do not invent version numbers or license information.

## 5. File Integrity

Raw dataset files must never be modified.

Generate SHA-256 checksums to verify file integrity.

Run:

sha256sum data/raw/squad_v2/train-v2.0.json
sha256sum data/raw/squad_v2/dev-v2.0.json
sha256sum data/raw/nq_open/NQ-open.train.jsonl
sha256sum data/raw/nq_open/NQ-open.dev.jsonl

Store the output in a checksum manifest.

## 6. Reproducibility

All experiments must use:
- The same frozen dataset versions.
- The same documented train and validation splits.
- The same retrieval corpus for comparable strategies.
- The same evaluation questions.
- Fixed experiment configurations.

Raw datasets must remain unchanged.
All transformations must be performed through reproducible scripts.
