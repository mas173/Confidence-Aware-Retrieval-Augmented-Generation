# Function & Code Reference (Phases 0–4)

Beginner-friendly guides explaining every module, import, class, function, parameter, return value, and line of code completed so far.

## Guides by Phase

| Phase | File | What you will learn |
| --- | --- | --- |
| **Phase 0** | [phase_0_environment.md](phase_0_environment.md) | Why we use `.venv`, what every installed Python & React package does, and how to verify your setup. |
| **Phase 1** | [phase_1_project_structure_and_config.md](phase_1_project_structure_and_config.md) | How folders are organized and how `backend/app/core/config.py` manages paths and environment variables. |
| **Phase 2** | [phase_2_datasets_and_normalization.md](phase_2_datasets_and_normalization.md) | How SQuAD 2.0 and NQ-Open are standardized into `QuestionRecord`, validated, exported to JSONL, and summarized. |
| **Phase 3** | [phase_3_ingestion_and_chunking.md](phase_3_ingestion_and_chunking.md) | How uploaded PDF/TXT files are validated, extracted, cleaned, chunked, deduplicated, saved safely, and served via FastAPI. |
| **Phase 4** | [phase_4_embeddings_and_faiss.md](phase_4_embeddings_and_faiss.md) | How chunks become normalized 384-dim vectors, get cached, indexed in FAISS, searched, saved/loaded, and deleted cleanly. |

## Quick Beginner Glossary

- **Schema (`BaseModel`)**: A Pydantic class that checks data has the exact right fields and types (like a strict form).
- **JSONL**: "JSON Lines" — a text file where every single line is one complete JSON object. Easy to read line by line even for huge datasets.
- **Chunk**: A smaller slice of a document that fits cleanly into retrieval and an AI model's context window.
- **Hash (`SHA-256`)**: A unique 64-character digital fingerprint of bytes or text. Same input → always same hash.
- **Embedding (Vector)**: A list of floating-point numbers representing the *meaning* of text.
- **L2 Normalization**: Scaling a vector so its length equals `1.0`, making inner product equal cosine similarity.
- **FAISS**: A fast library for storing vectors and finding the closest matches to a query vector.
- **Lazy Loading**: Waiting to load a heavy AI model into RAM until the first time it is actually needed.
