from datetime import datetime, timedelta, timezone

import numpy as np
from fastapi.testclient import TestClient

from backend.app.core.state import AppState
from backend.app.main import create_app
from backend.app.services.data_processing import ingestion
from backend.app.services.embeddings import EmbeddingService
from backend.app.services.generation import HuggingFaceGenerator


class _ApiFakeEmbedder:
    _VOCAB = ("paris", "france", "faiss", "vector", "python", "rag", "evidence")

    def __init__(self, *args, **kwargs):
        pass

    def get_sentence_embedding_dimension(self):
        return len(self._VOCAB)

    def encode(
        self,
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        rows = []
        for text in texts:
            low = text.lower()
            vec = np.array([float(low.count(t)) for t in self._VOCAB], dtype=np.float32)
            if np.linalg.norm(vec) == 0.0:
                vec[0] = 1.0
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.stack(rows, axis=0).astype(np.float32)


class _ApiFakePipeline:
    def __call__(self, prompt: str, **kwargs):
        return [{"generated_text": "Paris is the capital of France [E1]."}]


def _make_test_client(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(ingestion, "UPLOAD_DIR", uploads)

    emb = EmbeddingService(
        model_name="fake/api-emb",
        normalize_embeddings=True,
        model_factory=lambda *a, **kw: _ApiFakeEmbedder(),
    )
    gen = HuggingFaceGenerator(
        model_name="fake/api-llm",
        pipeline_factory=lambda *a, **kw: _ApiFakePipeline(),
    )
    state = AppState(
        db_path=tmp_path / "api.db",
        index_dir=tmp_path / "indexes",
        embeddings_dir=tmp_path / "embeddings",
        runs_dir=tmp_path / "runs",
        embedding_service=emb,
        generator=gen,
    )
    app = create_app(state=state)
    return TestClient(app), state


def test_full_api_lifecycle_upload_index_query_delete(tmp_path, monkeypatch):
    client, state = _make_test_client(tmp_path, monkeypatch)

    # 1. Health check
    assert client.get("/api/health").status_code == 200

    # 2. Query before indexing returns 400 clearly
    empty_q = client.post("/api/query", json={"question": "What is FAISS?"})
    assert empty_q.status_code == 400

    # 3. Upload two documents
    r1 = client.post(
        "/api/documents/upload",
        files={"file": ("paris.txt", b"Paris is the capital of France.", "text/plain")},
    )
    r2 = client.post(
        "/api/documents/upload",
        files={"file": ("faiss.txt", b"FAISS enables fast vector search for RAG evidence.", "text/plain")},
    )
    assert r1.status_code == 200 and r2.status_code == 200
    doc1_id = r1.json()["document_id"]
    doc2_id = r2.json()["document_id"]

    docs = client.get("/api/documents").json()
    assert len(docs) == 2
    assert all(d["is_indexed"] is False for d in docs)

    # 4. Index uploaded documents
    idx = client.post("/api/documents/index", json={})
    assert idx.status_code == 200
    assert idx.json()["num_vectors"] == 2
    docs_after = client.get("/api/documents").json()
    assert all(d["is_indexed"] is True for d in docs_after)

    # 5. Query all three strategies
    q_trad = client.post(
        "/api/query",
        json={"question": "Paris France", "strategy": "traditional_rag", "top_k": 2},
    )
    assert q_trad.status_code == 200
    assert q_trad.json()["strategy"] == "traditional_rag"
    assert q_trad.json()["debug"] is None

    q_thresh = client.post(
        "/api/query",
        json={
            "question": "Paris France",
            "strategy": "threshold_rag",
            "top_k": 2,
            "similarity_threshold": 0.9,
        },
    )
    assert q_thresh.status_code == 200
    assert q_thresh.json()["strategy"] == "threshold_rag"

    q_ca = client.post(
        "/api/query",
        json={
            "question": "Paris France",
            "strategy": "confidence_aware",
            "top_k": 2,
            "confidence_threshold": 0.4,
            "include_debug": True,
        },
    )
    assert q_ca.status_code == 200
    body = q_ca.json()
    assert body["strategy"] == "confidence_aware"
    assert body["confidence"] is not None
    assert "overall" in body["confidence"]
    assert body["debug"] is not None
    assert "evidence" in body["debug"]

    # Query logs stored in SQLite
    logs = state.repository.list_query_logs()
    assert len(logs) == 3

    # 6. Delete doc1 -> must disappear from list and from retrieval!
    del_res = client.delete(f"/api/documents/{doc1_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert del_res.json()["removed_vectors"] == 1

    remaining_docs = client.get("/api/documents").json()
    assert [d["document_id"] for d in remaining_docs] == [doc2_id]

    after_del_q = client.post(
        "/api/query",
        json={
            "question": "Paris France",
            "strategy": "traditional_rag",
            "top_k": 5,
            "include_debug": True,
        },
    )
    assert after_del_q.status_code == 200
    assert all(
        ev["document_id"] != doc1_id
        for ev in after_del_q.json()["debug"]["evidence"]
    )

    # Deleting unknown document returns 404
    assert client.delete("/api/documents/does-not-exist").status_code == 404


def test_experiments_endpoints_and_query_log_retention(tmp_path, monkeypatch):
    client, state = _make_test_client(tmp_path, monkeypatch)

    client.post(
        "/api/documents/upload",
        files={"file": ("geo.txt", b"Paris is the capital of France.", "text/plain")},
    )
    client.post("/api/documents/index", json={})

    run_resp = client.post(
        "/api/experiments/run",
        json={
            "experiment_name": "api_smoke",
            "strategy": "traditional_rag",
            "dataset": "synthetic",
            "split": "validation",
            "top_k": 1,
            "examples": [
                {
                    "example_id": "ex1",
                    "question": "Paris France",
                    "answers": ["Paris is the capital of France."],
                    "is_answerable": True,
                }
            ],
        },
    )
    assert run_resp.status_code == 200
    exp_id = run_resp.json()["experiment_id"]
    assert run_resp.json()["status"] == "completed"

    listed = client.get("/api/experiments").json()
    assert len(listed) == 1
    assert listed[0]["experiment_id"] == exp_id

    fetched = client.get(f"/api/experiments/{exp_id}")
    assert fetched.status_code == 200
    assert "metrics" in fetched.json()
    assert "timings" in fetched.json()

    assert client.get("/api/experiments/unknown-exp").status_code == 404

    # Retention pruning removes old query logs
    client.post("/api/query", json={"question": "Paris France", "strategy": "traditional_rag"})
    old_ts = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
    with state.repository._connect() as conn:
        conn.execute("UPDATE query_logs SET created_at = ?", (old_ts,))
    pruned = state.repository.prune_old_query_logs(retention_days=30)
    assert pruned == 1
    assert state.repository.list_query_logs() == []


def test_query_validation_errors(tmp_path, monkeypatch):
    client, _ = _make_test_client(tmp_path, monkeypatch)

    # Invalid strategy name -> 422
    r_bad_strat = client.post(
        "/api/query",
        json={"question": "Paris?", "strategy": "nonexistent"},
    )
    assert r_bad_strat.status_code == 422

    # Blank question -> 400
    r_blank = client.post(
        "/api/query",
        json={"question": "   ", "strategy": "traditional_rag"},
    )
    assert r_blank.status_code == 400
