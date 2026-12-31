from typing import AbstractSet, Any, Sequence


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")


def _unique_top_k(retrieved_ids: Sequence[str], k: int) -> list[str]:
    """Return up to k retrieved IDs preserving rank order without duplicates."""
    return list(dict.fromkeys(retrieved_ids[:k]))


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: AbstractSet[str] | Sequence[str],
    k: int,
) -> float:
    _validate_k(k)
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("relevant_ids must not be empty for Recall@K.")

    top_k = _unique_top_k(retrieved_ids, k)
    hits = sum(1 for item_id in top_k if item_id in relevant)
    return hits / len(relevant)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: AbstractSet[str] | Sequence[str],
    k: int,
) -> float:
    _validate_k(k)
    relevant = set(relevant_ids)

    top_k = _unique_top_k(retrieved_ids, k)
    hits = sum(1 for item_id in top_k if item_id in relevant)
    return hits / k


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: AbstractSet[str] | Sequence[str],
    k: int | None = None,
) -> float:
    if k is not None:
        _validate_k(k)
        candidates = retrieved_ids[:k]
    else:
        candidates = retrieved_ids

    relevant = set(relevant_ids)
    if not relevant:
        return 0.0

    for rank, item_id in enumerate(candidates, start=1):
        if item_id in relevant:
            return 1.0 / rank

    return 0.0


def evaluate_retrieval(
    queries_results: Sequence[dict[str, Any]],
    k_values: Sequence[int] = (1, 3, 5),
    include_per_query: bool = False,
) -> dict[str, Any]:
    """Compute Recall@K, Precision@K, and MRR across labeled queries.

    Each item in queries_results should contain:
      - "retrieved_ids": ordered list of retrieved chunk/passage IDs
      - "relevant_ids": collection of ground-truth relevant IDs
    Queries with empty relevant_ids are skipped and counted in num_skipped.
    """
    if not k_values:
        raise ValueError("k_values must not be empty.")
    for k in k_values:
        _validate_k(k)

    num_evaluated = 0
    num_skipped = 0
    rr_sum = 0.0
    recall_sums = {k: 0.0 for k in k_values}
    precision_sums = {k: 0.0 for k in k_values}
    per_query: list[dict[str, Any]] = []

    for item in queries_results:
        relevant = set(item.get("relevant_ids") or [])
        if not relevant:
            num_skipped += 1
            continue

        retrieved = list(item.get("retrieved_ids") or [])
        num_evaluated += 1

        rr = reciprocal_rank(retrieved, relevant)
        rr_sum += rr

        query_recalls: dict[str, float] = {}
        query_precisions: dict[str, float] = {}
        for k in k_values:
            r_k = recall_at_k(retrieved, relevant, k)
            p_k = precision_at_k(retrieved, relevant, k)
            recall_sums[k] += r_k
            precision_sums[k] += p_k
            query_recalls[str(k)] = r_k
            query_precisions[str(k)] = p_k

        if include_per_query:
            per_query.append({
                "query_id": item.get("query_id"),
                "reciprocal_rank": rr,
                "recall_at_k": query_recalls,
                "precision_at_k": query_precisions,
            })

    summary: dict[str, Any] = {
        "num_evaluated": num_evaluated,
        "num_skipped": num_skipped,
        "mrr": (rr_sum / num_evaluated) if num_evaluated else 0.0,
        "recall_at_k": {
            str(k): (recall_sums[k] / num_evaluated) if num_evaluated else 0.0
            for k in k_values
        },
        "precision_at_k": {
            str(k): (precision_sums[k] / num_evaluated) if num_evaluated else 0.0
            for k in k_values
        },
    }
    if include_per_query:
        summary["per_query"] = per_query
    return summary
