import re
from typing import Callable, Sequence

from backend.app.schemas.grounding import (
    CitationAudit,
    ClaimSupport,
    GroundingReport,
    SupportEvaluation,
)
from backend.app.schemas.query import QueryResult, SourceReference

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")
_INLINE_CITATION_RE = re.compile(r"\[(E\d+)\]")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# Common function words excluded from overlap. Negation words are kept intact.
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "from", "by", "with", "as",
    "and", "or", "but", "that", "this", "these", "those", "it", "its",
    "they", "them", "their", "we", "our", "he", "she", "his", "her",
})

_NEGATION_TERMS = frozenset({
    "not", "no", "never", "neither", "nor", "none", "nothing", "cannot",
    "cant", "wont", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt",
    "werent", "false",
})


def _tokenize_all(text: str) -> list[str]:
    return [tok.replace("'", "") for tok in _TOKEN_RE.findall((text or "").lower())]


def _tokenize_content(text: str) -> set[str]:
    return {tok for tok in _tokenize_all(text) if tok not in _STOPWORDS and len(tok) > 1}


def split_into_claims(answer_text: str) -> list[str]:
    """Split a generated answer into individual factual claim sentences."""
    if not answer_text or not answer_text.strip():
        return []

    raw_lines = [line.strip() for line in answer_text.splitlines() if line.strip()]
    claims: list[str] = []

    for line in raw_lines:
        # Remove common markdown bullet prefixes.
        cleaned_line = re.sub(r"^[-*•]\s+", "", line).strip()
        for piece in _SENTENCE_SPLIT_RE.split(cleaned_line):
            claim = piece.strip()
            # Skip empty strings or bare citation markers like "[E1]".
            without_cites = _INLINE_CITATION_RE.sub("", claim).strip(" .,:;")
            if without_cites:
                claims.append(claim)

    return claims


def validate_answer_citations(query_result: QueryResult) -> CitationAudit:
    """Verify every source reference maps back to real retrieved evidence."""
    evidence_chunk_ids = {item.chunk_id for item in query_result.evidence}
    missing_chunks: list[str] = []
    warnings: list[str] = []

    for src in query_result.sources:
        if src.chunk_id not in evidence_chunk_ids:
            if src.chunk_id not in missing_chunks:
                missing_chunks.append(src.chunk_id)

    unknown = list(dict.fromkeys(query_result.unknown_citations))
    abstention_clean = True

    if query_result.abstained and (query_result.sources or query_result.cited_evidence_ids):
        abstention_clean = False
        warnings.append(
            "Abstained response must not return cited sources or evidence IDs."
        )
    if missing_chunks:
        warnings.append(
            f"Found {len(missing_chunks)} source reference(s) missing from retrieved evidence."
        )
    if unknown:
        warnings.append(
            f"Answer contained unknown citation ID(s): {', '.join(unknown)}."
        )

    is_valid = (not missing_chunks) and (not unknown) and abstention_clean

    return CitationAudit(
        is_valid=is_valid,
        num_sources=len(query_result.sources),
        num_evidence=len(query_result.evidence),
        missing_evidence_chunk_ids=missing_chunks,
        unknown_citations=unknown,
        abstention_clean=abstention_clean,
        warnings=warnings,
    )


def _lexical_claim_entailment(claim: str, passage: str) -> tuple[bool, float, str]:
    """Conservative lexical entailment prototype with negation safeguard."""
    claim_text = _INLINE_CITATION_RE.sub("", claim)
    claim_tokens = _tokenize_content(claim_text)
    if not claim_tokens:
        return False, 0.0, "No content tokens found in claim."

    passage_tokens = _tokenize_content(passage)
    overlap = len(claim_tokens & passage_tokens) / len(claim_tokens)

    claim_neg = bool(set(_tokenize_all(claim_text)) & _NEGATION_TERMS)
    passage_neg = bool(set(_tokenize_all(passage)) & _NEGATION_TERMS)
    if claim_neg != passage_neg and overlap >= 0.4:
        return False, overlap, "Negation mismatch between claim and passage."

    supported = overlap >= 0.6
    reason = (
        f"Lexical content overlap ({overlap:.2f}) meets threshold (0.60)."
        if supported
        else f"Lexical content overlap ({overlap:.2f}) is below threshold (0.60)."
    )
    return supported, overlap, reason


def evaluate_claim_support(
    answer_text: str,
    sources: Sequence[SourceReference],
    claim_entailment_fn: Callable[[str, str], bool | float] | None = None,
    support_threshold: float = 0.6,
) -> SupportEvaluation:
    """Measure the fraction of factual claims supported by cited source passages.

    If a claim contains inline [E#] tags, it is checked strictly against those
    cited sources (when present in sources). Otherwise it is checked against all
    verified sources returned with the answer.
    """
    method = (
        "custom_claim_entailment"
        if claim_entailment_fn is not None
        else "lexical_entailment_prototype"
    )
    limitations = (
        []
        if claim_entailment_fn is not None
        else [
            "Automated lexical overlap cannot verify paraphrases or subtle semantic "
            "entailment; validate a human-reviewed sample or plug in an NLI model."
        ]
    )

    claims = split_into_claims(answer_text)
    if not claims:
        return SupportEvaluation(
            method=method,
            support_rate=None,
            supported_count=0,
            total_claims=0,
            claims=[],
            limitations=limitations,
        )

    source_by_eid: dict[str, SourceReference] = {
        src.evidence_id: src
        for src in sources
        if src.evidence_id is not None
    }

    claim_results: list[ClaimSupport] = []
    supported_count = 0

    for claim in claims:
        cited_ids = list(dict.fromkeys(_INLINE_CITATION_RE.findall(claim)))
        if cited_ids:
            candidate_sources = [
                source_by_eid[eid]
                for eid in cited_ids
                if eid in source_by_eid
            ]
        else:
            candidate_sources = list(sources)

        if not candidate_sources:
            claim_results.append(
                ClaimSupport(
                    claim=claim,
                    supported=False,
                    cited_ids=cited_ids,
                    supporting_chunk_ids=[],
                    best_overlap=0.0,
                    reason=(
                        "Cited evidence ID(s) are not present in verified sources."
                        if cited_ids
                        else "No verified source passages available."
                    ),
                )
            )
            continue

        supporting_chunks: list[str] = []
        best_score = 0.0
        best_reason = "No candidate passage supported this claim."
        claim_text = _INLINE_CITATION_RE.sub("", claim).strip()

        for src in candidate_sources:
            passage = src.passage or ""
            if not passage.strip():
                continue

            if claim_entailment_fn is not None:
                raw_outcome = claim_entailment_fn(claim_text, passage)
                if isinstance(raw_outcome, bool):
                    is_entailed = raw_outcome
                    score = 1.0 if is_entailed else 0.0
                else:
                    score = max(0.0, min(1.0, float(raw_outcome)))
                    is_entailed = score >= support_threshold
                reason = (
                    "Supported by custom entailment evaluator."
                    if is_entailed
                    else "Not supported by custom entailment evaluator."
                )
            else:
                is_entailed, score, reason = _lexical_claim_entailment(claim, passage)

            if score >= best_score:
                best_score = score
                if not supporting_chunks or is_entailed:
                    best_reason = reason

            if is_entailed:
                supporting_chunks.append(src.chunk_id)

        claim_supported = len(supporting_chunks) > 0
        if claim_supported:
            supported_count += 1

        claim_results.append(
            ClaimSupport(
                claim=claim,
                supported=claim_supported,
                cited_ids=cited_ids,
                supporting_chunk_ids=supporting_chunks,
                best_overlap=best_score,
                reason=best_reason,
            )
        )

    return SupportEvaluation(
        method=method,
        support_rate=supported_count / len(claims),
        supported_count=supported_count,
        total_claims=len(claims),
        claims=claim_results,
        limitations=limitations,
    )


def evaluate_query_grounding(
    query_result: QueryResult,
    claim_entailment_fn: Callable[[str, str], bool | float] | None = None,
    support_threshold: float = 0.6,
) -> GroundingReport:
    """Audit citations and (for answered queries) compute claim-level support."""
    citation_audit = validate_answer_citations(query_result)

    if query_result.abstained:
        return GroundingReport(
            query_id=query_result.query_id,
            strategy=query_result.strategy,
            abstained=True,
            citation_audit=citation_audit,
            support=None,
            metadata={"note": "Answer abstained; claim support is not applicable."},
        )

    support = evaluate_claim_support(
        answer_text=query_result.answer,
        sources=query_result.sources,
        claim_entailment_fn=claim_entailment_fn,
        support_threshold=support_threshold,
    )
    return GroundingReport(
        query_id=query_result.query_id,
        strategy=query_result.strategy,
        abstained=False,
        citation_audit=citation_audit,
        support=support,
    )
