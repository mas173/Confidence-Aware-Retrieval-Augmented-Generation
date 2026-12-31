# Function & Code Reference (Phases 0–13)

Beginner-friendly guides explaining every module, import, class, function, parameter, return value, and line of code completed so far.

## Guides by Phase

| Phase | File | What you will learn |
| --- | --- | --- |
| **Phase 0** | [phase_0_environment.md](phase_0_environment.md) | Why we use `.venv`, what every installed Python & React package does, and how to verify your setup. |
| **Phase 1** | [phase_1_project_structure_and_config.md](phase_1_project_structure_and_config.md) | How folders are organized and how `backend/app/core/config.py` manages paths and environment variables. |
| **Phase 2** | [phase_2_datasets_and_normalization.md](phase_2_datasets_and_normalization.md) | How SQuAD 2.0 and NQ-Open are standardized into `QuestionRecord`, validated, exported to JSONL, and summarized. |
| **Phase 3** | [phase_3_ingestion_and_chunking.md](phase_3_ingestion_and_chunking.md) | How uploaded PDF/TXT files are validated, extracted, cleaned, chunked, deduplicated, saved safely, and served via FastAPI. |
| **Phase 4** | [phase_4_embeddings_and_faiss.md](phase_4_embeddings_and_faiss.md) | How chunks become normalized 384-dim vectors, get cached, indexed in FAISS, searched, saved/loaded, and deleted cleanly. |
| **Phase 5** | [phase_5_semantic_retrieval.md](phase_5_semantic_retrieval.md) | How `SemanticRetriever` returns standardized `Evidence` objects and how `Recall@K`, `Precision@K`, and `MRR` evaluate retrieval quality. |
| **Phase 6** | [phase_6_traditional_rag.md](phase_6_traditional_rag.md) | How `HuggingFaceGenerator` builds grounded prompts, validates `[E#]` citations, and powers the E1 `TraditionalRAG` baseline. |
| **Phase 7** | [phase_7_threshold_rag.md](phase_7_threshold_rag.md) | How `ThresholdRAG` (E2) applies a fixed cosine similarity gate and how threshold grid tuning selects a cutoff on validation data. |
| **Phase 8** | [phase_8_confidence_engine.md](phase_8_confidence_engine.md) | How the five indicators (`S`, `R`, `A`, `C`, `Q`) and `ConfidenceEngine` score evidence reliability with duplicate collapse, contradiction checks, and explanations. |
| **Phase 9** | [phase_9_adaptive_retrieval.md](phase_9_adaptive_retrieval.md) | How `AdaptiveController` performs bounded retrieval expansion, enforces safeguard checks, abstains safely, and powers E3 `ConfidenceAwareRAG`. |
| **Phase 10** | [phase_10_grounding_and_citations.md](phase_10_grounding_and_citations.md) | How citation auditing verifies source traceability and how claim-level support evaluation measures `Answer Support Rate`. |
| **Phase 11** | [phase_11_evaluation_and_calibration.md](phase_11_evaluation_and_calibration.md) | How the shared evaluation harness, QA metrics (`EM`/`F1`), calibration (`ECE`/`Brier`, Platt/isotonic), ablations, and statistical tests work. |
| **Phase 12** | [phase_12_fastapi_backend.md](phase_12_fastapi_backend.md) | How SQLite persistence, shared `AppState`, CORS, logging, and all 9 FastAPI SRS endpoints tie the entire backend together. |
| **Phase 13** | [phase_13_react_frontend.md](phase_13_react_frontend.md) | How the React web app connects to FastAPI via Axios and renders Dashboard, Documents, QA, and Research Dashboard pages. |

## Quick Beginner Glossary

- **Schema (`BaseModel`)**: A Pydantic class that checks data has the exact right fields and types (like a strict form).
- **JSONL**: "JSON Lines" — a text file where every single line is one complete JSON object. Easy to read line by line even for huge datasets.
- **Chunk**: A smaller slice of a document that fits cleanly into retrieval and an AI model's context window.
- **Hash (`SHA-256`)**: A unique 64-character digital fingerprint of bytes or text. Same input → always same hash.
- **Embedding (Vector)**: A list of floating-point numbers representing the *meaning* of text.
- **L2 Normalization**: Scaling a vector so its length equals `1.0`, making inner product equal cosine similarity.
- **FAISS**: A fast library for storing vectors and finding the closest matches to a query vector.
- **Lazy Loading**: Waiting to load a heavy AI model into RAM until the first time it is actually needed.
- **Recall@K**: Fraction of all known relevant passages that appeared inside the top `K` results.
- **Precision@K**: Fraction of the top `K` returned slots that were actually relevant.
- **MRR (Mean Reciprocal Rank)**: Average of `1 / rank` of the first relevant result across queries (higher means relevant passages rank nearer the top).
- **Abstract Base Class (`ABC`)**: A blueprint class that cannot be used directly, forcing subclasses (like `TraditionalRAG` or `HuggingFaceGenerator`) to implement a consistent method name and signature.
- **Abstention**: Choosing to say *"the available evidence is insufficient"* instead of guessing an unsupported answer.
- **Similarity Threshold Gate**: A fixed cutoff rule keeping only passages with `score >= threshold` before calling the LLM.
- **Jaccard Overlap**: A similarity ratio between two sets: shared items divided by total unique items (`|A ∩ B| / |A ∪ B|`).
- **Composite Confidence Indicator**: A weighted score in `[0, 1]` summarizing evidence quality — *not* automatically a calibrated probability until fitted on labeled validation data.
- **Bounded Adaptive Retrieval**: Expanding `top_k` only up to hard caps (`max_k`, `max_rounds`) with duplicate detection so the search loop can never run forever.
- **Answer Support Rate**: Fraction of factual claims inside a generated answer that are actually supported by its cited evidence passages.
- **Selective Risk**: Error rate measured *only* on the questions the system actually chose to answer (excluding abstentions).
- **ECE & Brier Score**: Calibration metrics checking whether predicted *probabilities* match real-world accuracy frequencies.
- **CORS**: Browser security rule allowing the React app (`localhost:5173`) to send requests to the FastAPI backend (`localhost:8000`).
- **Dependency Injection (`Depends`)**: Passing shared objects (like `AppState`) into route functions automatically so production and tests stay cleanly decoupled.
- **Component (React)**: A reusable JavaScript function returning UI markup (like `ConfidencePanel` or `BarChart`).
