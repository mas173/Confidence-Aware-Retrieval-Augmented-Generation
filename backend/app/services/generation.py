import re
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence

from backend.app.core.config import (
    LLM_MAX_NEW_TOKENS,
    LLM_MODEL,
    LLM_TASK,
    LLM_TEMPERATURE,
)
from backend.app.schemas.query import AnswerResult, SourceReference
from backend.app.schemas.retrieval import Evidence

PROMPT_VERSION = "grounding_v1"

SYSTEM_PROMPT = (
    "You answer questions using only the evidence supplied below.\n"
    "If the evidence does not contain the answer, say that the available "
    "evidence is insufficient. Do not use outside knowledge.\n"
    "Cite supporting evidence IDs for factual statements.\n"
    "Do not invent sources."
)

USER_PROMPT_TEMPLATE = (
    "Question: {question}\n\n"
    "Evidence:\n{context}"
)

INSUFFICIENT_EVIDENCE_ANSWER = (
    "I cannot answer reliably because the available evidence is insufficient."
)

_CITATION_PATTERN = re.compile(r"\[(E\d+)\]")

_INSUFFICIENT_PHRASES = (
    "evidence is insufficient",
    "insufficient evidence",
    "not enough information",
    "cannot answer from the available evidence",
    "cannot answer reliably",
)


def format_context(
    evidence: Sequence[Evidence],
) -> tuple[str, dict[str, Evidence]]:
    """Format evidence objects into numbered prompt blocks ([E1], [E2], ...).

    Returns (context_text, evidence_map) where evidence_map maps each label
    such as "E1" back to the original Evidence object for citation checking.
    """
    blocks: list[str] = []
    evidence_map: dict[str, Evidence] = {}

    for index, item in enumerate(evidence, start=1):
        label = f"E{index}"
        evidence_map[label] = item
        source_header = (
            f"document={item.document_id}, "
            f"page={item.page_number}, "
            f"chunk={item.chunk_id}"
        )
        blocks.append(f"[{label}] {source_header}\n{item.text}")

    return "\n\n".join(blocks), evidence_map


def build_prompt(
    question: str,
    evidence: Sequence[Evidence],
) -> tuple[str, str, dict[str, Evidence]]:
    """Build the grounding system prompt, user prompt, and citation map."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    context_text, evidence_map = format_context(evidence)
    user_prompt = USER_PROMPT_TEMPLATE.format(
        question=question.strip(),
        context=context_text if context_text else "(no evidence provided)",
    )
    return SYSTEM_PROMPT, user_prompt, evidence_map


def to_source_reference(
    item: Evidence,
    evidence_id: str | None = None,
) -> SourceReference:
    """Create a verified SourceReference solely from our own Evidence object."""
    metadata = item.metadata or {}
    filename = metadata.get("document_name") or metadata.get("filename")
    return SourceReference(
        evidence_id=evidence_id,
        chunk_id=item.chunk_id,
        document_id=item.document_id,
        page_number=item.page_number,
        score=item.score,
        rank=item.rank,
        filename=str(filename) if filename is not None else None,
        passage=item.text,
    )


def extract_and_validate_citations(
    answer_text: str,
    evidence_map: dict[str, Evidence],
) -> tuple[list[SourceReference], list[str], list[str]]:
    """Find [E#] citations in model output and validate them against evidence_map.

    Returns (valid_sources, valid_ids, unknown_ids) preserving first-seen order
    with duplicates removed.
    """
    seen: set[str] = set()
    valid_sources: list[SourceReference] = []
    valid_ids: list[str] = []
    unknown_ids: list[str] = []

    for label in _CITATION_PATTERN.findall(answer_text or ""):
        if label in seen:
            continue
        seen.add(label)

        if label in evidence_map:
            valid_ids.append(label)
            valid_sources.append(
                to_source_reference(evidence_map[label], evidence_id=label)
            )
        else:
            unknown_ids.append(label)

    return valid_sources, valid_ids, unknown_ids


def _looks_like_abstention(answer_text: str) -> bool:
    lowered = (answer_text or "").strip().lower()
    if not lowered:
        return True
    return any(phrase in lowered for phrase in _INSUFFICIENT_PHRASES)


class Generator(ABC):
    """Replaceable interface for grounded answer generation."""

    model_name: str = "abstract-generator"

    @abstractmethod
    def generate(
        self,
        question: str,
        evidence: Sequence[Evidence],
    ) -> AnswerResult:
        raise NotImplementedError


class HuggingFaceGenerator(Generator):
    """Lazy-loading Hugging Face Transformers adapter for small local models."""

    def __init__(
        self,
        model_name: str = LLM_MODEL,
        task: str = LLM_TASK,
        max_new_tokens: int = LLM_MAX_NEW_TOKENS,
        temperature: float = LLM_TEMPERATURE,
        device: int | str | None = None,
        prompt_version: str = PROMPT_VERSION,
        pipeline_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("LLM model_name must not be empty.")
        if task not in {"text2text-generation", "text-generation"}:
            raise ValueError(
                f"Unsupported LLM task '{task}'. "
                "Supported tasks: text2text-generation, text-generation."
            )
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if temperature < 0.0:
            raise ValueError("temperature must be non-negative.")

        self.model_name = model_name
        self.task = task
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = device
        self.prompt_version = prompt_version
        self._pipeline_factory = pipeline_factory
        self._pipeline: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        if self._pipeline_factory is not None:
            self._pipeline = self._pipeline_factory(
                self.task,
                model=self.model_name,
                device=self.device,
            )
            return self._pipeline

        from transformers import pipeline

        kwargs: dict[str, Any] = {"model": self.model_name}
        if self.device is not None:
            kwargs["device"] = self.device
        self._pipeline = pipeline(self.task, **kwargs)
        return self._pipeline

    def generate(
        self,
        question: str,
        evidence: Sequence[Evidence],
    ) -> AnswerResult:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must not be empty.")

        start = time.perf_counter()

        # Never fabricate an answer or citation when no evidence was supplied.
        if not evidence:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AnswerResult(
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                abstained=True,
                sources=[],
                cited_evidence_ids=[],
                unknown_citations=[],
                prompt_version=self.prompt_version,
                model_name=self.model_name,
                generation_ms=elapsed_ms,
            )

        system_prompt, user_prompt, evidence_map = build_prompt(question, evidence)
        full_prompt = f"{system_prompt}\n\n{user_prompt}"

        pipe = self._load_pipeline()
        gen_kwargs: dict[str, Any] = {"max_new_tokens": self.max_new_tokens}
        if self.temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
        else:
            gen_kwargs["do_sample"] = False

        if self.task == "text-generation":
            gen_kwargs["return_full_text"] = False

        outputs = pipe(full_prompt, **gen_kwargs)
        raw_text = ""
        if outputs and isinstance(outputs, list):
            first = outputs[0]
            if isinstance(first, dict):
                raw_text = str(first.get("generated_text", ""))
            else:
                raw_text = str(first)

        answer_text = raw_text.strip()
        abstained = _looks_like_abstention(answer_text)

        if abstained:
            if not answer_text:
                answer_text = INSUFFICIENT_EVIDENCE_ANSWER
            sources: list[SourceReference] = []
            cited_ids: list[str] = []
            unknown_ids: list[str] = []
        else:
            valid_sources, cited_ids, unknown_ids = extract_and_validate_citations(
                answer_text,
                evidence_map,
            )
            # If the model answered without explicit [E#] tags and did not invent
            # invalid citations, preserve the real evidence supplied to the prompt.
            if valid_sources:
                sources = valid_sources
            elif not unknown_ids:
                sources = [
                    to_source_reference(item, evidence_id=label)
                    for label, item in evidence_map.items()
                ]
            else:
                sources = []

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AnswerResult(
            answer=answer_text,
            abstained=abstained,
            sources=sources,
            cited_evidence_ids=cited_ids,
            unknown_citations=unknown_ids,
            prompt_version=self.prompt_version,
            model_name=self.model_name,
            generation_ms=elapsed_ms,
        )
