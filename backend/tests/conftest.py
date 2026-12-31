import pytest

from backend.app.core.state import AppState
from backend.app.main import app


@pytest.fixture(autouse=True)
def _isolate_default_app_state(tmp_path_factory):
    """Redirect the default module-level FastAPI app away from real artifacts/."""
    isolated = tmp_path_factory.mktemp("app_state")
    original_state = app.state.rag
    app.state.rag = AppState(
        db_path=isolated / "test_metadata.db",
        index_dir=isolated / "indexes",
        embeddings_dir=isolated / "embeddings",
        runs_dir=isolated / "runs",
    )
    try:
        yield
    finally:
        app.state.rag = original_state
