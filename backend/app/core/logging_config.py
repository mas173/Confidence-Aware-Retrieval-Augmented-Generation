import logging

from backend.app.core.config import LOG_LEVEL


def configure_logging(level: str = LOG_LEVEL) -> logging.Logger:
    """Configure structured server logging so tracebacks stay out of API responses."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("confidence_aware_rag")
