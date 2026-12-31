import math
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, Field

from backend.app.core.config import (
    INITIAL_TOP_K,
    MAX_RETRIEVAL_ROUNDS,
    MAX_TOP_K,
    RETRIEVAL_STEP,
)
from backend.app.schemas.confidence import ConfidenceResult
from backend.app.schemas.retrieval import Evidence
from backend.app.services.confidence import ConfidenceEngine
from backend.app.services.retrieval import SemanticRetriever


class AdaptiveAction(BaseModel):
    """Decision returned by AdaptiveController.decide()."""

    action: Literal["accept", "retrieve_more", "abstain"]
    next_k: int | None = None
    effective_threshold: float = Field(ge=0.0, le=1.0)
    reason: str


class AdaptiveOutcome(BaseModel):
    """Final result produced after running the bounded adaptive retrieval loop."""

    accepted: bool
    action: Literal["accept", "abstain"]
    evidence_status: Literal["sufficient", "insufficient"]
    evidence: list[Evidence] = Field(default_factory=list)
    confidence: ConfidenceResult
    retrieval_rounds: int = Field(ge=1)
    reason: str
    round_history: list[dict[str, Any]] = Field(default_factory=list)


def _merge_and_rerank(
    existing: Sequence[Evidence],
    candidates: Sequence[Evidence],
    seen_ids: set[str],
) -> tuple[list[Evidence], list[Evidence]]:
    """Append unseen candidates and refresh rank ordering without duplicates."""
    new_items = [item for item in candidates if item.chunk_id not in seen_ids]
    if not new_items:
        return list(existing), []

    merged = list(existing) + new_items
    for item in new_items:
        seen_ids.add(item.chunk_id)

    metric = (merged[0].metadata or {}).get("metric", "cosine_ip")
    reverse = metric != "l2_distance"
    merged.sort(key=lambda item: item.score, reverse=reverse)

    reranked = [
        item.model_copy(update={"rank": rank})
        for rank, item in enumerate(merged, start=1)
    ]
    return reranked, new_items


class AdaptiveController:
    """Bounded adaptive retrieval and evidence-sufficiency abstention controller."""

    def __init__(
        self,
        initial_k: int = INITIAL_TOP_K,
        max_k: int = MAX_TOP_K,
        max_rounds: int = MAX_RETRIEVAL_ROUNDS,
        step: int = RETRIEVAL_STEP,
        base_threshold: float | None = None,
        min_relevance: float = 0.35,
        min_coverage: float = 0.40,
        allow_contradiction: bool = False,
        threshold_adjuster: Callable[[str, ConfidenceResult, int, float], float] | None = None,
        min_threshold: float = 0.40,
        max_threshold: float = 0.90,
    ) -> None:
        for name, value in (("initial_k", initial_k), ("max_k", max_k), ("step", step)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if max_k < initial_k:
            raise ValueError("max_k must be greater than or equal to initial_k.")
        if not isinstance(max_rounds, int) or isinstance(max_rounds, bool) or max_rounds < 0:
            raise ValueError("max_rounds must be a non-negative integer.")
        for name, value in (
            ("min_relevance", min_relevance),
            ("min_coverage", min_coverage),
            ("min_threshold", min_threshold),
            ("max_threshold", max_threshold),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number.")
            if not (0.0 <= float(value) <= 1.0):
                raise ValueError(f"{name} must be in [0.0, 1.0].")
        if min_threshold > max_threshold:
            raise ValueError("min_threshold must be <= max_threshold.")
        if base_threshold is not None:
            if (
                isinstance(base_threshold, bool)
                or not isinstance(base_threshold, (int, float))
                or not (0.0 <= float(base_threshold) <= 1.0)
            ):
                raise ValueError("base_threshold must be in [0.0, 1.0].")

        self.initial_k = initial_k
        self.max_k = max_k
        self.max_rounds = max_rounds
        self.step = step
        self.base_threshold = float(base_threshold) if base_threshold is not None else None
        self.min_relevance = float(min_relevance)
        self.min_coverage = float(min_coverage)
        self.allow_contradiction = allow_contradiction
        self.threshold_adjuster = threshold_adjuster
        self.min_threshold = float(min_threshold)
        self.max_threshold = float(max_threshold)

    def effective_threshold(
        self,
        question: str,
        confidence: ConfidenceResult,
        round_number: int,
    ) -> float:
        base = self.base_threshold if self.base_threshold is not None else confidence.threshold
        if self.threshold_adjuster is None:
            return base
        adjusted = float(self.threshold_adjuster(question, confidence, round_number, base))
        if not math.isfinite(adjusted):
            return base
        return max(self.min_threshold, min(self.max_threshold, adjusted))

    def is_evidence_sufficient(
        self,
        confidence: ConfidenceResult,
        threshold: float,
    ) -> tuple[bool, list[str]]:
        failures: list[str] = []

        if confidence.overall < threshold:
            failures.append(
                f"Composite confidence ({confidence.overall:.2f}) is below threshold ({threshold:.2f})."
            )
        if not self.allow_contradiction and confidence.has_contradiction:
            failures.append("Independent evidence passages are contradictory.")
        if confidence.components.relevance < self.min_relevance:
            failures.append(
                f"Evidence relevance ({confidence.components.relevance:.2f}) is below minimum ({self.min_relevance:.2f})."
            )
        if confidence.components.coverage < self.min_coverage:
            failures.append(
                f"Question coverage ({confidence.components.coverage:.2f}) is below minimum ({self.min_coverage:.2f})."
            )

        return (len(failures) == 0), failures

    def decide(
        self,
        question: str,
        confidence: ConfidenceResult,
        current_count: int,
        round_number: int,
    ) -> AdaptiveAction:
        threshold = self.effective_threshold(question, confidence, round_number)

        if current_count == 0:
            return AdaptiveAction(
                action="abstain",
                next_k=None,
                effective_threshold=threshold,
                reason="No evidence passages were retrieved.",
            )

        sufficient, failures = self.is_evidence_sufficient(confidence, threshold)
        if sufficient:
            return AdaptiveAction(
                action="accept",
                next_k=None,
                effective_threshold=threshold,
                reason="Evidence satisfies confidence threshold and safeguard checks.",
            )

        reason = " ".join(failures)
        if current_count >= self.max_k or round_number >= self.max_rounds:
            suffix = (
                f" Reached maximum retrieval count ({self.max_k})."
                if current_count >= self.max_k
                else f" Reached maximum retrieval rounds ({self.max_rounds})."
            )
            return AdaptiveAction(
                action="abstain",
                next_k=None,
                effective_threshold=threshold,
                reason=reason + suffix,
            )

        next_k = min(self.max_k, max(current_count + self.step, current_count * 2))
        return AdaptiveAction(
            action="retrieve_more",
            next_k=next_k,
            effective_threshold=threshold,
            reason=reason,
        )

    def run(
        self,
        question: str,
        retriever: SemanticRetriever,
        confidence_engine: ConfidenceEngine,
    ) -> AdaptiveOutcome:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must not be empty.")

        clean_question = question.strip()
        evidence = retriever.search(clean_question, top_k=self.initial_k)
        seen_ids = {item.chunk_id for item in evidence}
        retrieval_runs: list[list[str]] = [[item.chunk_id for item in evidence]] if evidence else []
        round_history: list[dict[str, Any]] = []

        last_confidence: ConfidenceResult | None = None
        total_rounds = 0

        for round_number in range(self.max_rounds + 1):
            total_rounds = round_number + 1
            confidence = confidence_engine.score(
                clean_question,
                evidence,
                retrieval_runs=retrieval_runs if retrieval_runs else None,
            )
            last_confidence = confidence

            decision = self.decide(
                clean_question,
                confidence,
                current_count=len(evidence),
                round_number=round_number,
            )
            round_history.append({
                "round": total_rounds,
                "num_evidence": len(evidence),
                "overall": confidence.overall,
                "threshold": decision.effective_threshold,
                "action": decision.action,
                "next_k": decision.next_k,
                "reason": decision.reason,
            })

            if decision.action == "accept":
                return AdaptiveOutcome(
                    accepted=True,
                    action="accept",
                    evidence_status="sufficient",
                    evidence=evidence,
                    confidence=confidence,
                    retrieval_rounds=total_rounds,
                    reason=decision.reason,
                    round_history=round_history,
                )

            if decision.action == "abstain" or decision.next_k is None:
                return AdaptiveOutcome(
                    accepted=False,
                    action="abstain",
                    evidence_status="insufficient",
                    evidence=evidence,
                    confidence=confidence,
                    retrieval_rounds=total_rounds,
                    reason=decision.reason,
                    round_history=round_history,
                )

            candidates = retriever.search(clean_question, top_k=decision.next_k)
            retrieval_runs.append([item.chunk_id for item in candidates])
            evidence, new_items = _merge_and_rerank(evidence, candidates, seen_ids)

            if not new_items:
                exhaust_reason = (
                    f"{decision.reason} No new unique passages were returned."
                )
                round_history[-1]["action"] = "abstain"
                round_history[-1]["reason"] = exhaust_reason
                return AdaptiveOutcome(
                    accepted=False,
                    action="abstain",
                    evidence_status="insufficient",
                    evidence=evidence,
                    confidence=confidence,
                    retrieval_rounds=total_rounds,
                    reason=exhaust_reason,
                    round_history=round_history,
                )

            # Enforce hard cap even if a custom retriever returns extra items.
            if len(evidence) > self.max_k:
                evidence = evidence[: self.max_k]

        assert last_confidence is not None
        return AdaptiveOutcome(
            accepted=False,
            action="abstain",
            evidence_status="insufficient",
            evidence=evidence,
            confidence=last_confidence,
            retrieval_rounds=total_rounds,
            reason="Maximum retrieval rounds reached without sufficient evidence.",
            round_history=round_history,
        )
