import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from backend.app.core.config import DB_PATH
from backend.app.schemas.document import DocumentProcessingReport
from backend.app.schemas.experiment import ExperimentConfig, ExperimentRunSummary
from backend.app.schemas.query import QueryResult


class MetadataRepository:
    """SQLite persistence for documents, chunks, experiments, results, and query logs."""

    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    storage_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    file_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    total_pages INTEGER,
                    total_text_characters INTEGER NOT NULL,
                    total_chunks INTEGER NOT NULL,
                    duplicate_chunks INTEGER NOT NULL,
                    is_indexed INTEGER NOT NULL DEFAULT 0,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    page_number INTEGER,
                    start_offset INTEGER NOT NULL,
                    end_offset INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    canonical_chunk_id TEXT NOT NULL,
                    is_duplicate INTEGER NOT NULL DEFAULT 0,
                    chunker_version TEXT NOT NULL,
                    chunk_size INTEGER NOT NULL,
                    chunk_overlap INTEGER NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    experiment_name TEXT NOT NULL,
                    dataset TEXT NOT NULL,
                    split TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    status TEXT NOT NULL,
                    run_dir TEXT NOT NULL,
                    num_examples INTEGER NOT NULL,
                    config_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiment_results (
                    experiment_id TEXT PRIMARY KEY,
                    metrics_json TEXT NOT NULL,
                    timings_json TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS query_logs (
                    query_id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    collection_id TEXT NOT NULL,
                    abstained INTEGER NOT NULL,
                    confidence_score REAL,
                    retrieval_rounds INTEGER NOT NULL,
                    answer TEXT NOT NULL,
                    evidence_status TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_document(self, report: DocumentProcessingReport) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, filename, storage_name, file_type,
                    file_size_bytes, file_sha256, status, total_pages,
                    total_text_characters, total_chunks, duplicate_chunks,
                    is_indexed, warnings_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.document_id,
                    report.original_filename,
                    report.storage_name,
                    report.file_type,
                    report.file_size_bytes,
                    report.file_sha256,
                    report.status,
                    report.total_pages,
                    report.total_text_characters,
                    report.total_chunks,
                    report.duplicate_chunks,
                    0,
                    json.dumps(report.warnings),
                    now,
                ),
            )
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, document_name, page_number,
                    start_offset, end_offset, text, content_hash,
                    canonical_chunk_id, is_duplicate, chunker_version,
                    chunk_size, chunk_overlap
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.document_id,
                        c.document_name,
                        c.page_number,
                        c.start_offset,
                        c.end_offset,
                        c.text,
                        c.content_hash,
                        c.canonical_chunk_id,
                        int(c.is_duplicate),
                        c.chunker_version,
                        c.chunk_size,
                        c.chunk_overlap,
                    )
                    for c in report.chunks
                ],
            )

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_doc(row) for row in rows]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return self._row_to_doc(row) if row is not None else None

    def get_chunks(self, document_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                rows = conn.execute(
                    f"SELECT * FROM chunks WHERE document_id IN ({placeholders}) "
                    "ORDER BY rowid ASC",
                    tuple(document_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chunks ORDER BY rowid ASC"
                ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            d["is_duplicate"] = bool(d["is_duplicate"])
            results.append(d)
        return results

    def mark_documents_indexed(
        self,
        document_ids: Sequence[str],
        indexed: bool = True,
    ) -> None:
        if not document_ids:
            return
        placeholders = ",".join("?" for _ in document_ids)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE documents SET is_indexed = ? WHERE document_id IN ({placeholders})",
                (int(indexed), *document_ids),
            )

    def delete_document(self, document_id: str) -> dict[str, Any] | None:
        doc = self.get_document(document_id)
        if doc is None:
            return None
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,),
            )
        return doc

    def save_experiment(
        self,
        summary: ExperimentRunSummary,
        config: ExperimentConfig,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, experiment_name, dataset, split,
                    strategy, status, run_dir, num_examples, config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary.experiment_id,
                    summary.experiment_name,
                    summary.dataset,
                    summary.split,
                    summary.strategy,
                    summary.status,
                    summary.run_dir,
                    summary.num_examples,
                    config.model_dump_json(),
                    summary.created_at,
                ),
            )
            conn.execute(
                """
                INSERT INTO experiment_results (
                    experiment_id, metrics_json, timings_json
                ) VALUES (?, ?, ?)
                """,
                (
                    summary.experiment_id,
                    json.dumps(summary.metrics),
                    json.dumps(summary.timings),
                ),
            )

    def list_experiments(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC"
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            d["config"] = json.loads(d.pop("config_json"))
            results.append(d)
        return results

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT e.*, r.metrics_json, r.timings_json
                FROM experiments e
                LEFT JOIN experiment_results r
                  ON e.experiment_id = r.experiment_id
                WHERE e.experiment_id = ?
                """,
                (experiment_id,),
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["config"] = json.loads(d.pop("config_json"))
        metrics_raw = d.pop("metrics_json", None)
        timings_raw = d.pop("timings_json", None)
        d["metrics"] = json.loads(metrics_raw) if metrics_raw else {}
        d["timings"] = json.loads(timings_raw) if timings_raw else {}
        return d

    def log_query(self, result: QueryResult, collection_id: str = "default") -> None:
        now = datetime.now(timezone.utc).isoformat()
        conf_score = result.confidence.overall if result.confidence is not None else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_logs (
                    query_id, question, strategy, collection_id, abstained,
                    confidence_score, retrieval_rounds, answer,
                    evidence_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.query_id,
                    result.question,
                    result.strategy,
                    collection_id,
                    int(result.abstained),
                    conf_score,
                    result.retrieval_rounds,
                    result.answer,
                    result.evidence_status,
                    now,
                ),
            )

    def list_query_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM query_logs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            d["abstained"] = bool(d["abstained"])
            out.append(d)
        return out

    def prune_old_query_logs(self, retention_days: int) -> int:
        if retention_days < 0:
            raise ValueError("retention_days must be non-negative.")
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=retention_days)
        ).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM query_logs WHERE created_at < ?",
                (cutoff,),
            )
            return cursor.rowcount

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["is_indexed"] = bool(d["is_indexed"])
        d["warnings"] = json.loads(d.pop("warnings_json", "[]"))
        return d
