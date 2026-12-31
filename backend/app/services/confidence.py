import hashlib
import math
import re
from itertools import combinations
from typing import Any, Callable, Sequence

from backend.app.core.config import CONFIDENCE_THRESHOLD, CONFIDENCE_WEIGHTS
from backend.app.schemas.confidence import (
    ConfidenceComponents,
    ConfidenceResult,
    IndicatorScore,
)
from backend.app.schemas.retrieval import Evidence

INDICATOR_NAMES = (
    "semantic_similarity",
    "relevance",
    "agreement",
    "coverage",
    "consistency",
)

# Function words excluded from lexical overlap so content terms drive matching.
# Negation words (not, no, never, cannot, etc.) are intentionally NOT excluded.
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "about",
    "and", "or", "but", "if", "then", "than", "that", "this", "these", "those",
    "it", "its", "they", "them", "their", "we", "our", "you", "your", "he",
    "she", "his", "her", "what", "which", "who", "whom", "whose", "when",
    "where", "why", "how", "do", "does", "did", "have", "has", "had", "can",
    "could", "would", "should", "may", "might", "will", "shall", "into", "up",
})

_NEGATION_TERMS = frozenset({
    "not", "no", "never", "neither", "nor", "none", "nothing", "cannot",
    "cant", "wont", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt",
    "werent", "false", "denied", "contradicts", "unlike",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_FACET_SPLIT_RE = re.compile(r"\s*(?:;|,\s+and\s+|\band\b|\bas well as\b)\s*", re.IGNORECASE)


def clip01(value: float) -> float:
    """Validate finiteness and clamp a numeric score into [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Score must be a finite number, got {type(value).__name__}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Score must be finite, got {value}.")
    return max(0.0, min(1.0, num))


def _tokenize_all(text: str) -> list[str]:
    return [tok.replace("'", "") for tok in _TOKEN_RE.findall((text or "").lower())]


def _tokenize_content(text: str) -> set[str]:
    return {tok for tok in _tokenize_all(text) if tok not in _STOPWORDS and len(tok) > 1}


def jaccard_overlap(items_a: Sequence[str] | set[str], items_b: Sequence[str] | set[str]) -> float:
    """Compute Jaccard similarity |A ∩ B| / |A ∪ B| in [0.0, 1.0]."""
    set_a = set(items_a)
    set_b = set(items_b)
    if not set_a and not set_b:
        return 0.0
    union_size = len(set_a | set_b)
    return len(set_a & set_b) / union_size if union_size else 0.0


def validate_weights(
    weights: Sequence[float] | dict[str, float],
) -> tuple[float, float, float, float, float]:
    """Ensure exactly 5 non-negative finite weights summing to 1.0."""
    if isinstance(weights, dict):
        if set(weights.keys()) != set(INDICATOR_NAMES):
            raise ValueError(
                f"Weight dict keys must exactly match {INDICATOR_NAMES}."
            )
        ordered = [weights[name] for name in INDICATOR_NAMES]
    else:
        ordered = list(weights)

    if len(ordered) != 5:
        raise ValueError("Exactly 5 weights are required for (S, R, A, C, Q).")

    cleaned: list[float] = []
    for w in ordered:
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise ValueError("All weights must be finite numbers.")
        fw = float(w)
        if not math.isfinite(fw) or fw < 0.0:
            raise ValueError("All weights must be finite and non-negative.")
        cleaned.append(fw)

    weight_sum = sum(cleaned)
    if abs(weight_sum - 1.0) >= 1e-6:
        raise ValueError(f"Weights must sum to 1.0, got {weight_sum:.6f}.")

    return (cleaned[0], cleaned[1], cleaned[2], cleaned[3], cleaned[4])


def combine(
    S: float,
    R: float,
    A: float,
    C: float,
    Q: float,
    weights: Sequence[float] | dict[str, float],
) -> float:
    """Compute the composite weighted confidence indicator in [0.0, 1.0].

    Confidence(E, q) = w1*S + w2*R + w3*A + w4*C + w5*Q
    """
    scores = [S, R, A, C, Q]
    for idx, val in enumerate(scores):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Indicator at index {idx} must be numeric.")
        if not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
            raise ValueError(f"Indicator at index {idx} must be in [0.0, 1.0], got {val}.")

    w = validate_weights(weights)
    total = (
        w[0] * float(S)
        + w[1] * float(R)
        + w[2] * float(A)
        + w[3] * float(C)
        + w[4] * float(Q)
    )
    return clip01(total)


def _canonical_text_hash(item: Evidence) -> str:
    meta_hash = (item.metadata or {}).get("content_hash")
    if meta_hash:
        return str(meta_hash)
    normalized = " ".join((item.text or "").strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def collapse_duplicates(
    evidence: Sequence[Evidence],
    near_dup_jaccard: float = 0.85,
) -> tuple[list[Evidence], int]:
    """Keep only independent passages by collapsing exact and near-duplicates."""
    threshold = clip01(near_dup_jaccard)
    kept: list[Evidence] = []
    seen_hashes: set[str] = set()
    kept_token_sets: list[set[str]] = []
    collapsed = 0

    for item in evidence:
        text_hash = _canonical_text_hash(item)
        if text_hash in seen_hashes:
            collapsed += 1
            continue

        tokens = _tokenize_content(item.text)
        is_near_dup = False
        if tokens:
            for existing_tokens in kept_token_sets:
                if existing_tokens and jaccard_overlap(tokens, existing_tokens) >= threshold:
                    is_near_dup = True
                    break

        if is_near_dup:
            collapsed += 1
            continue

        seen_hashes.add(text_hash)
        kept_token_sets.append(tokens)
        kept.append(item)

    return kept, collapsed


def compute_semantic_similarity(
    evidence: Sequence[Evidence],
    top_n: int = 3,
    aggregation: str = "mean",
    metric: str = "cosine_ip",
) -> IndicatorScore:
    """Indicator S: aggregate normalized query-to-evidence similarity scores."""
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    if aggregation not in {"mean", "max"}:
        raise ValueError("aggregation must be 'mean' or 'max'.")
    if metric != "cosine_ip":
        raise ValueError(
            f"Unsupported metric '{metric}' for semantic similarity indicator. "
            "Only 'cosine_ip' is supported directly."
        )

    if not evidence:
        return IndicatorScore(
            name="semantic_similarity",
            score=0.0,
            raw_score=None,
            method=f"{aggregation}_top_{top_n}",
            is_missing=True,
            details={"top_n": top_n, "count": 0},
            warnings=["No retrieved evidence available."],
        )

    for item in evidence:
        item_metric = (item.metadata or {}).get("metric")
        if item_metric is not None and item_metric != metric:
            raise ValueError(
                f"Evidence metric '{item_metric}' does not match expected '{metric}'."
            )

    raw_scores = sorted((float(e.score) for e in evidence), reverse=True)
    top_raw = raw_scores[:top_n]
    normalized = [clip01(s) for s in top_raw]

    agg_raw = (sum(top_raw) / len(top_raw)) if aggregation == "mean" else top_raw[0]
    agg_score = (sum(normalized) / len(normalized)) if aggregation == "mean" else normalized[0]
    spread = (max(normalized) - min(normalized)) if len(normalized) > 1 else 0.0

    return IndicatorScore(
        name="semantic_similarity",
        score=clip01(agg_score),
        raw_score=agg_raw,
        method=f"{aggregation}_top_{top_n}",
        is_missing=False,
        details={
            "normalization": "clip_0_1",
            "metric": metric,
            "top_n": top_n,
            "used_count": len(top_raw),
            "top_score": normalized[0],
            "mean_top_n": sum(normalized) / len(normalized),
            "score_spread": spread,
        },
    )


def _lexical_relevance(question: str, passage: str) -> float:
    q_tokens = _tokenize_content(question)
    if not q_tokens:
        return 0.0
    p_tokens = _tokenize_content(passage)
    return len(q_tokens & p_tokens) / len(q_tokens)


def compute_relevance(
    question: str,
    evidence: Sequence[Evidence],
    relevance_scorer: Callable[[str, str], float] | None = None,
) -> IndicatorScore:
    """Indicator R: mean query-passage relevance independent of raw vector similarity.

    Accepts an injectable cross-encoder or classifier via relevance_scorer(q, text).
    Falls back to a documented lexical-overlap prototype when no model is supplied.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    if not evidence:
        return IndicatorScore(
            name="relevance",
            score=0.0,
            raw_score=None,
            method="cross_encoder" if relevance_scorer else "lexical_overlap_prototype",
            is_missing=True,
            details={"passage_scores": []},
            warnings=["No retrieved evidence available."],
        )

    scorer = relevance_scorer or _lexical_relevance
    method = "custom_relevance_scorer" if relevance_scorer else "lexical_overlap_prototype"
    warnings: list[str] = []
    if relevance_scorer is None:
        warnings.append(
            "Using lexical-overlap prototype for relevance; validate or replace "
            "with a cross-encoder/classifier for final research runs."
        )

    passage_scores = [clip01(scorer(question.strip(), item.text)) for item in evidence]
    mean_score = sum(passage_scores) / len(passage_scores)

    return IndicatorScore(
        name="relevance",
        score=clip01(mean_score),
        raw_score=mean_score,
        method=method,
        is_missing=False,
        details={
            "passage_scores": [
                {"chunk_id": item.chunk_id, "score": score}
                for item, score in zip(evidence, passage_scores)
            ],
        },
        warnings=warnings,
    )


def _pair_agreement_prototype(text_a: str, text_b: str) -> dict[str, Any]:
    tokens_a = _tokenize_content(text_a)
    tokens_b = _tokenize_content(text_b)
    all_a = set(_tokenize_all(text_a))
    all_b = set(_tokenize_all(text_b))

    subject_a = tokens_a - _NEGATION_TERMS
    subject_b = tokens_b - _NEGATION_TERMS
    overlap = jaccard_overlap(subject_a, subject_b)

    neg_a = bool(all_a & _NEGATION_TERMS)
    neg_b = bool(all_b & _NEGATION_TERMS)
    has_polarity_conflict = overlap >= 0.4 and (neg_a != neg_b)

    nums_a = {tok for tok in subject_a if tok.isdigit()}
    nums_b = {tok for tok in subject_b if tok.isdigit()}
    has_numeric_conflict = (
        overlap >= 0.35
        and bool(nums_a)
        and bool(nums_b)
        and nums_a != nums_b
        and not (nums_a & nums_b)
    )

    contradiction = has_polarity_conflict or has_numeric_conflict
    pair_score = 0.0 if contradiction else overlap
    return {
        "score": clip01(pair_score),
        "contradiction": contradiction,
        "conflict_type": (
            "negation" if has_polarity_conflict
            else "numeric" if has_numeric_conflict
            else None
        ),
    }


def compute_agreement(
    evidence: Sequence[Evidence],
    pair_agreement_scorer: Callable[[str, str], dict[str, Any] | float] | None = None,
    single_passage_policy: float = 0.5,
    near_dup_jaccard: float = 0.85,
) -> IndicatorScore:
    """Indicator A: agreement among independent (deduplicated) evidence passages."""
    independent, duplicates_collapsed = collapse_duplicates(
        evidence,
        near_dup_jaccard=near_dup_jaccard,
    )

    if not independent:
        return IndicatorScore(
            name="agreement",
            score=0.0,
            raw_score=None,
            method="no_evidence",
            is_missing=True,
            details={"num_independent_passages": 0, "duplicates_collapsed": duplicates_collapsed},
            warnings=["No retrieved evidence available."],
        )

    if len(independent) == 1:
        policy_score = clip01(single_passage_policy)
        warning = (
            "Only one independent passage available; agreement is unknown and "
            f"assigned the documented neutral policy score ({policy_score:.2f})."
        )
        if duplicates_collapsed > 0:
            warning += (
                f" ({duplicates_collapsed} duplicate/near-duplicate passage(s) "
                "were collapsed so they do not inflate agreement.)"
            )
        return IndicatorScore(
            name="agreement",
            score=policy_score,
            raw_score=None,
            method="single_passage_policy",
            is_missing=True,
            details={
                "num_independent_passages": 1,
                "duplicates_collapsed": duplicates_collapsed,
                "num_pairs": 0,
                "contradiction_pairs": 0,
                "has_contradiction": False,
            },
            warnings=[warning],
        )

    scorer = pair_agreement_scorer or _pair_agreement_prototype
    method = (
        "custom_pair_agreement_scorer"
        if pair_agreement_scorer
        else "proposition_overlap_with_negation_check"
    )
    warnings: list[str] = []
    if pair_agreement_scorer is None:
        warnings.append(
            "Using heuristic overlap/negation prototype for agreement; validate "
            "or replace with an NLI model for final research runs."
        )

    pair_scores: list[float] = []
    contradiction_pairs = 0
    for item_a, item_b in combinations(independent, 2):
        outcome = scorer(item_a.text, item_b.text)
        if isinstance(outcome, dict):
            score = clip01(outcome["score"])
            is_conflict = bool(outcome.get("contradiction", False))
        else:
            score = clip01(outcome)
            is_conflict = False
        pair_scores.append(score)
        if is_conflict:
            contradiction_pairs += 1

    mean_score = sum(pair_scores) / len(pair_scores)
    has_contradiction = contradiction_pairs > 0
    if has_contradiction:
        warnings.append(
            f"Detected {contradiction_pairs} contradictory independent evidence pair(s)."
        )

    return IndicatorScore(
        name="agreement",
        score=clip01(mean_score),
        raw_score=mean_score,
        method=method,
        is_missing=False,
        details={
            "num_independent_passages": len(independent),
            "duplicates_collapsed": duplicates_collapsed,
            "num_pairs": len(pair_scores),
            "contradiction_pairs": contradiction_pairs,
            "has_contradiction": has_contradiction,
        },
        warnings=warnings,
    )


def _default_extract_facets(question: str) -> list[str]:
    cleaned = question.strip().rstrip("?!.")
    parts = [p.strip() for p in _FACET_SPLIT_RE.split(cleaned) if p.strip()]
    facets: list[str] = []
    for part in parts:
        if _tokenize_content(part):
            facets.append(part)
    return facets if facets else ([cleaned] if cleaned else [])


def _default_facet_supported(facet: str, evidence: Sequence[Evidence]) -> bool:
    facet_tokens = _tokenize_content(facet)
    if not facet_tokens:
        return False
    needed = len(facet_tokens) if len(facet_tokens) <= 2 else math.ceil(0.5 * len(facet_tokens))
    for item in evidence:
        passage_tokens = _tokenize_content(item.text)
        if len(facet_tokens & passage_tokens) >= needed:
            return True
    return False


def compute_coverage(
    question: str,
    evidence: Sequence[Evidence],
    facet_extractor: Callable[[str], list[str]] | None = None,
    facet_support_fn: Callable[[str, Sequence[Evidence]], bool] | None = None,
) -> IndicatorScore:
    """Indicator C: fraction of distinct question facets supported by evidence."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    method = (
        "custom_facet_coverage"
        if (facet_extractor or facet_support_fn)
        else "facet_term_coverage_prototype"
    )
    if not evidence:
        return IndicatorScore(
            name="coverage",
            score=0.0,
            raw_score=None,
            method=method,
            is_missing=True,
            details={"supported_facets": [], "unsupported_facets": [], "total_facets": 0},
            warnings=["No retrieved evidence available."],
        )

    extractor = facet_extractor or _default_extract_facets
    support_check = facet_support_fn or _default_facet_supported

    facets = extractor(question.strip())
    if not facets:
        return IndicatorScore(
            name="coverage",
            score=0.0,
            raw_score=None,
            method=method,
            is_missing=True,
            details={"supported_facets": [], "unsupported_facets": [], "total_facets": 0},
            warnings=["Could not extract any question facets."],
        )

    supported = [f for f in facets if support_check(f, evidence)]
    unsupported = [f for f in facets if f not in supported]
    score = len(supported) / len(facets)

    warnings: list[str] = []
    if not (facet_extractor or facet_support_fn):
        warnings.append(
            "Using clause/term prototype for coverage; validate with multi-part "
            "questions or replace with a semantic facet evaluator."
        )

    return IndicatorScore(
        name="coverage",
        score=clip01(score),
        raw_score=score,
        method=method,
        is_missing=False,
        details={
            "supported_facets": supported,
            "unsupported_facets": unsupported,
            "supported_count": len(supported),
            "total_facets": len(facets),
        },
        warnings=warnings,
    )


def compute_consistency(
    evidence: Sequence[Evidence],
    retrieval_runs: Sequence[Sequence[str]] | None = None,
    missing_policy: float = 0.5,
) -> IndicatorScore:
    """Indicator Q: mean pairwise Jaccard overlap across controlled retrieval runs."""
    runs: list[list[str]] = (
        [list(r) for r in retrieval_runs]
        if retrieval_runs is not None
        else [[item.chunk_id for item in evidence]] if evidence else []
    )

    if not runs:
        return IndicatorScore(
            name="consistency",
            score=0.0,
            raw_score=None,
            method="no_evidence",
            is_missing=True,
            details={"num_runs": 0, "num_pairs": 0},
            warnings=["No retrieved evidence available."],
        )

    if len(runs) < 2:
        policy_score = clip01(missing_policy)
        return IndicatorScore(
            name="consistency",
            score=policy_score,
            raw_score=None,
            method="single_run_policy",
            is_missing=True,
            details={"num_runs": len(runs), "num_pairs": 0},
            warnings=[
                "Fewer than two retrieval runs provided; consistency is unknown "
                f"and assigned the documented policy score ({policy_score:.2f})."
            ],
        )

    overlaps = [
        jaccard_overlap(run_a, run_b)
        for run_a, run_b in combinations(runs, 2)
    ]
    mean_overlap = sum(overlaps) / len(overlaps)

    return IndicatorScore(
        name="consistency",
        score=clip01(mean_overlap),
        raw_score=mean_overlap,
        method="mean_pairwise_jaccard",
        is_missing=False,
        details={
            "num_runs": len(runs),
            "num_pairs": len(overlaps),
            "pairwise_overlaps": overlaps,
        },
    )


class ConfidenceEngine:
    """Combines the 5 normalized indicators (S, R, A, C, Q) with explanations."""

    def __init__(
        self,
        weights: Sequence[float] | dict[str, float] = CONFIDENCE_WEIGHTS,
        threshold: float = CONFIDENCE_THRESHOLD,
        top_n_similarity: int = 3,
        similarity_aggregation: str = "mean",
        single_passage_agreement_policy: float = 0.5,
        missing_consistency_policy: float = 0.5,
        near_dup_jaccard: float = 0.85,
        low_relevance_guard: float = 0.35,
        low_coverage_guard: float = 0.40,
        relevance_scorer: Callable[[str, str], float] | None = None,
        pair_agreement_scorer: Callable[[str, str], dict[str, Any] | float] | None = None,
        facet_extractor: Callable[[str], list[str]] | None = None,
        facet_support_fn: Callable[[str, Sequence[Evidence]], bool] | None = None,
    ) -> None:
        self.weights = validate_weights(weights)
        self.threshold = clip01(threshold)
        self.top_n_similarity = top_n_similarity
        self.similarity_aggregation = similarity_aggregation
        self.single_passage_agreement_policy = clip01(single_passage_agreement_policy)
        self.missing_consistency_policy = clip01(missing_consistency_policy)
        self.near_dup_jaccard = clip01(near_dup_jaccard)
        self.low_relevance_guard = clip01(low_relevance_guard)
        self.low_coverage_guard = clip01(low_coverage_guard)
        self.relevance_scorer = relevance_scorer
        self.pair_agreement_scorer = pair_agreement_scorer
        self.facet_extractor = facet_extractor
        self.facet_support_fn = facet_support_fn

    def score(
        self,
        question: str,
        evidence: Sequence[Evidence],
        retrieval_runs: Sequence[Sequence[str]] | None = None,
        metric: str = "cosine_ip",
    ) -> ConfidenceResult:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must not be empty.")

        s_ind = compute_semantic_similarity(
            evidence,
            top_n=self.top_n_similarity,
            aggregation=self.similarity_aggregation,
            metric=metric,
        )
        r_ind = compute_relevance(
            question,
            evidence,
            relevance_scorer=self.relevance_scorer,
        )
        a_ind = compute_agreement(
            evidence,
            pair_agreement_scorer=self.pair_agreement_scorer,
            single_passage_policy=self.single_passage_agreement_policy,
            near_dup_jaccard=self.near_dup_jaccard,
        )
        c_ind = compute_coverage(
            question,
            evidence,
            facet_extractor=self.facet_extractor,
            facet_support_fn=self.facet_support_fn,
        )
        q_ind = compute_consistency(
            evidence,
            retrieval_runs=retrieval_runs,
            missing_policy=self.missing_consistency_policy,
        )

        overall = combine(
            s_ind.score,
            r_ind.score,
            a_ind.score,
            c_ind.score,
            q_ind.score,
            self.weights,
        )

        has_contradiction = bool(a_ind.details.get("has_contradiction", False))
        reasons: list[str] = []

        if not evidence:
            status = "insufficient"
            reasons.append("No evidence passages were retrieved.")
        else:
            if has_contradiction:
                reasons.append("Independent evidence passages appear contradictory.")
            if r_ind.score < self.low_relevance_guard:
                reasons.append("Retrieved passages show low relevance to the question.")
            if c_ind.score < self.low_coverage_guard:
                reasons.append("Question coverage is incomplete.")
            if a_ind.is_missing:
                reasons.append("Agreement is unknown with only one independent passage.")
            if q_ind.is_missing:
                reasons.append("Retrieval consistency was not measured across multiple runs.")
            if overall < self.threshold:
                reasons.append(
                    f"Composite confidence ({overall:.2f}) is below threshold ({self.threshold:.2f})."
                )

            if (
                overall >= self.threshold
                and not has_contradiction
                and r_ind.score >= self.low_relevance_guard
                and c_ind.score >= self.low_coverage_guard
            ):
                status = "sufficient"
            else:
                status = "review_or_retrieve_more"

        components = ConfidenceComponents(
            semantic_similarity=s_ind.score,
            relevance=r_ind.score,
            agreement=a_ind.score,
            coverage=c_ind.score,
            consistency=q_ind.score,
            overall=overall,
        )

        return ConfidenceResult(
            overall=overall,
            components=components,
            indicator_details={
                "semantic_similarity": s_ind,
                "relevance": r_ind,
                "agreement": a_ind,
                "coverage": c_ind,
                "consistency": q_ind,
            },
            weights={name: w for name, w in zip(INDICATOR_NAMES, self.weights)},
            threshold=self.threshold,
            status=status,
            has_contradiction=has_contradiction,
            reasons=reasons,
            is_calibrated_probability=False,
        )


def select_confidence_weights(
    validation_records: Sequence[dict[str, Any]],
    candidate_weights: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Select the predeclared weight vector minimizing validation MSE.

    Each record must contain:
      - "components": tuple/list of 5 normalized scores (S, R, A, C, Q)
      - "label": binary target (0 or 1, e.g., supported and correct)
    """
    if not validation_records:
        raise ValueError("validation_records must not be empty.")
    if not candidate_weights:
        raise ValueError("candidate_weights must not be empty.")

    evaluated: list[dict[str, Any]] = []
    for raw_w in candidate_weights:
        w = validate_weights(raw_w)
        sq_errors: list[float] = []
        for rec in validation_records:
            s, r, a, c, q = rec["components"]
            label = float(rec["label"])
            if label not in (0.0, 1.0):
                raise ValueError("Validation label must be binary (0 or 1).")
            pred = combine(s, r, a, c, q, w)
            sq_errors.append((pred - label) ** 2)
        evaluated.append({
            "weights": {name: val for name, val in zip(INDICATOR_NAMES, w)},
            "mse": sum(sq_errors) / len(sq_errors),
        })

    best = min(evaluated, key=lambda row: row["mse"])
    return {"best": best, "candidates": evaluated}
