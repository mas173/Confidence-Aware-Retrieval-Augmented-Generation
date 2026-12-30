
# Dataset Split Policy

## 1. Purpose

This document defines how training, validation and test
data will be used in the Confidence-Aware RAG project.

The purpose is to prevent data leakage and ensure fair
comparison between the three RAG approaches.

## 2. Available Dataset Splits

### SQuAD 2.0

| Split | Records | Answerable | Unanswerable |
|---|---:|---:|---:|
| Train | 130,319 | 86,821 | 43,498 |
| Validation | 11,873 | 5,928 | 5,945 |

### NQ-Open

| Split | Records | Answerable | Unanswerable |
|---|---:|---:|---:|
| Train | 87,925 | 87,925 | 0 |
| Validation | 3,610 | 3,610 | 0 |

## 3. Training Data

Training data will be used for:
- Developing the retrieval pipeline.
- Testing document chunking methods.
- Developing confidence indicators.
- Experimenting with retrieval parameters.
- Developing the answer generation pipeline.

Training data must not be treated as final evaluation data.

## 4. Validation Data

Validation data will be used for:
- Selecting confidence weights.
- Selecting similarity thresholds.
- Selecting retrieval parameters.
- Comparing prompt configurations.
- Evaluating preliminary system performance.

Validation data may be used repeatedly during development.

## 5. Test Data

A final test set must be established before final evaluation.

The test set must:
- Remain separate from training and validation.
- Not be used to tune confidence weights.
- Not be used to select thresholds.
- Not be used for prompt optimization.
- Be evaluated only after system configurations
  have been frozen.

The test-set construction method must be documented.

Do not call a randomly created subset an official
test split.

## 6. Fair Comparison Policy

All three approaches must use the same:

1. Evaluation questions.
2. Retrieval corpus.
3. Embedding model.
4. Language model.
5. Chunking configuration.
6. Retrieval parameters, except parameters that
   define the strategy being evaluated.
7. Evaluation metrics.

The approaches are:

- Traditional RAG
- Similarity-Threshold RAG
- Confidence-Aware RAG

## 7. Data Leakage Prevention

For SQuAD 2.0:

- Preserve the original paragraph contexts.
- Record the supporting paragraph associated
  with each question.
- Measure whether the retrieval system retrieves
  the supporting paragraph.
- Do not provide the gold paragraph directly to
  the generator when retrieval fails.

For NQ-Open:

- Use a separately documented passage corpus.
- Record the corpus snapshot and extraction method.
- Document how answer annotations are mapped
  to supporting passages.
- If reliable supporting passage annotations
  are unavailable, report answer quality separately
  from evidence retrieval metrics.

## 8. Reproducibility

Record:
- Random seed.
- Dataset version.
- Split configuration.
- Corpus version.
- Embedding model.
- Language model.
- Chunk size and overlap.
- Retrieval top-K.
- Confidence thresholds.
- Experiment configuration.

Final test results must not be used to change
the system configuration.
