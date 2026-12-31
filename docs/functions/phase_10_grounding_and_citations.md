# Phase 10 — Grounded Generation, Citations & Claim Support (Beginner's Guide)

## What is Phase 10?

An LLM can write a **very smooth, confident-sounding answer** that is still **wrong or made up** — or cite `[E1]` for a fact that `[E1]` never actually says!

Earlier in Phase 6 (`generation.py`), we already built:
- `format_context()` (numbering chunks `[E1]`, `[E2]`, ... with `document`, `page`, and `chunk` metadata),
- `build_prompt()` (grounding system rules),
- `to_source_reference()` (building citations solely from our own `Evidence` objects), and
- `extract_and_validate_citations()` (flagging unknown `[E#]` tags).

Phase 10 finishes Section 13 of the handbook by adding **two verification checks** inside `grounding.py`:
1. **Citation Audit (`validate_answer_citations`)**: confirms every returned source traces back to real retrieved evidence and abstentions never leak fabricated sources.
2. **Claim Support Evaluation (`evaluate_claim_support`)**: splits the answer into individual factual claims and checks whether each claim is supported by the **specific passage it cited** (ready to calculate `Answer Support Rate` in Phase 11!).

Think of Phase 10 like a **fact-checking editor** reviewing an essay before publication:
- First check: *"Are all footnotes real books from the library?"* (`CitationAudit`)
- Second check: *"Does footnote `[E1]` actually back up sentence 1?"* (`SupportEvaluation`)

---

## 1. Schemas: `backend/app/schemas/grounding.py`

Source: [grounding.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/schemas/grounding.py)

| Class | What it represents | Key fields |
| --- | --- | --- |
| `CitationAudit` | Pass/fail check on citation integrity. | `is_valid`, `num_sources`, `num_evidence`, `missing_evidence_chunk_ids`, `unknown_citations`, `abstention_clean`, `warnings` |
| `ClaimSupport` | Support check for **one** factual sentence from the answer. | `claim`, `supported`, `cited_ids`, `supporting_chunk_ids`, `best_overlap`, `reason` |
| `SupportEvaluation` | Claim-level support score across the whole answer. | `method`, `support_rate` (`0..1` or `None`), `supported_count`, `total_claims`, `claims`, `limitations` |
| `GroundingReport` | Combined citation + support report for one `QueryResult`. | `query_id`, `strategy`, `abstained`, `citation_audit`, `support`, `metadata` |

---

## 2. Grounding & Support Service: `backend/app/services/grounding.py`

Source: [grounding.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/app/services/grounding.py)

### Modules Imported

| Import | Type | Why it is imported |
| --- | --- | --- |
| `import re` | Python built-in | Splits answers into sentences, strips bullet markers, finds `[E#]` tags, and tokenizes words. |
| `from typing import Callable, Sequence` | Python built-in | Supports an injectable NLI/LLM entailment checker (`claim_entailment_fn`). |
| `CitationAudit`, `ClaimSupport`, `GroundingReport`, `SupportEvaluation`, `QueryResult`, `SourceReference` | Our project (`schemas/`) | Validated input and output schemas. |

### Functions

#### 1. `split_into_claims(answer_text: str) -> list[str]`
Breaks a generated answer into individual factual sentences:
- Splits on newlines and sentence boundaries (`(?<=[.!?])\s+(?=[A-Z0-9\[(])`).
- Strips markdown bullet prefixes (`- `, `* `, `• `).
- Skips empty lines and standalone citation markers like `"[E1]"`.

#### 2. `validate_answer_citations(query_result: QueryResult) -> CitationAudit`
Audits a `QueryResult` for three guarantees:
1. Every `SourceReference.chunk_id` in `query_result.sources` actually exists in `query_result.evidence`.
2. `query_result.unknown_citations` is empty (no invented `[E99]` tags).
3. If `abstained=True`, both `sources` and `cited_evidence_ids` are empty (`abstention_clean=True`).

Returns `is_valid=True` **only** when all three pass.

#### 3. `_lexical_claim_entailment(claim: str, passage: str) -> tuple[bool, float, str]`
Default lightweight entailment prototype:
- Strips `[E#]` tags from the claim and removes stopwords (while **keeping negation words** like `not`, `never`, `cannot`).
- Computes `overlap = len(claim_tokens & passage_tokens) / len(claim_tokens)`.
- **Negation safeguard:** if one side contains negation and the other doesn't (with overlap `>= 0.4`), immediately returns `False` (`"Negation mismatch between claim and passage."`).
- Otherwise marks supported when `overlap >= 0.6`.

#### 4. `evaluate_claim_support(answer_text, sources, claim_entailment_fn=None, support_threshold=0.6) -> SupportEvaluation`
- **Strict citation scoping:** if a claim says `"Berlin is the capital of Germany [E1]."`, it checks **only `[E1]`** — even if `[E2]` happens to talk about Berlin! That catches wrong/sloppy citations.
- If a claim cites an unknown ID (e.g. `[E9]`), it fails immediately.
- If a claim has no inline `[E#]` tags, it checks against all verified `sources` returned with the answer.
- **Swappable hook:** pass any NLI model or LLM judge via `claim_entailment_fn(claim_text, passage) -> bool | float`.
- **Transparency:** when using the lexical prototype, explicitly populates `limitations` noting that paraphrases and subtle entailment require an NLI model or human review.

```text
support_rate = supported_claims / total_claims
```

#### 5. `evaluate_query_grounding(query_result, claim_entailment_fn=None, support_threshold=0.6) -> GroundingReport`
Runs `validate_answer_citations()` on every `QueryResult`.
- If `abstained=True` → sets `support=None` (abstentions are **not** falsely penalized as `0.0` unsupported hallucinations!).
- If answered → runs `evaluate_claim_support()` and attaches the full breakdown.

---

## Tests Covering Phase 10

See [test_grounding.py](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/backend/tests/test_grounding.py) (6 tests):
- `test_split_into_claims_handles_bullets_and_bare_citations`
- `test_validate_answer_citations_catches_fabricated_and_unknown_sources`
- `test_evaluate_claim_support_partial_and_negation_safeguard`
- `test_evaluate_claim_support_respects_inline_citation_scope`
- `test_evaluate_claim_support_accepts_custom_entailment_evaluator`
- `test_evaluate_query_grounding_handles_answered_and_abstained`
