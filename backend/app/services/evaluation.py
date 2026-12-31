import json
import math
import platform
import re
import string
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from scipy import stats

from backend.app.core.config import CONFIDENCE_WEIGHTS, EXPERIMENTS_RUNS_DIR
from backend.app.schemas.experiment import ExperimentConfig, ExperimentRunSummary
from backend.app.schemas.query import QueryResult
from backend.app.services.confidence import validate_weights
from backend.app.services.generation import Generator
from backend.app.services.grounding import evaluate_query_grounding
from backend.app.services.retrieval import SemanticRetriever
from backend.app.services.retrieval_metrics import evaluate_retrieval
from backend.app.strategies.base import RetrievalStrategy

_CITATION_RE = re.compile(r"\[E\d+\]")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_INDICATOR_INDEX = {"S": 0, "R": 1, "A": 2, "C": 3, "Q": 4}

ABLATION_NAMES = (
    "full",
    "without_S",
    "without_R",
    "without_A",
    "without_C",
    "without_Q",
    "without_adaptive",
    "without_abstention",
)


def normalize_answer(text: str) -> str:
    """SQuAD-style answer normalization (also strips inline [E#] citations)."""
    cleaned = _CITATION_RE.sub(" ", text or "")
    cleaned = cleaned.lower()
    cleaned = "".join(ch for ch in cleaned if ch not in string.punctuation)
    cleaned = _ARTICLES_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def exact_match_score(prediction: str, references: Sequence[str]) -> float:
    """Return 1.0 if normalized prediction equals any accepted reference."""
    if not references:
        return 0.0
    norm_pred = normalize_answer(prediction)
    return 1.0 if any(norm_pred == normalize_answer(ref) for ref in references) else 0.0


def token_f1_score(prediction: str, references: Sequence[str]) -> float:
    """Return maximum token-level F1 overlap against accepted reference answers."""
    if not references:
        return 0.0
    pred_tokens = normalize_answer(prediction).split()
    best_f1 = 0.0

    for ref in references:
        ref_tokens = normalize_answer(ref).split()
        if not pred_tokens and not ref_tokens:
            return 1.0
        if not pred_tokens or not ref_tokens:
            continue
        common = Counter(pred_tokens) & Counter(ref_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall = num_same / len(ref_tokens)
        f1 = 2.0 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1

    return best_f1


def build_ablation_weights(
    drop_indicator: str | None = None,
    base_weights: Sequence[float] = CONFIDENCE_WEIGHTS,
) -> tuple[float, float, float, float, float]:
    """Zero out one indicator (S, R, A, C, or Q) and renormalize the rest to 1.0."""
    weights = list(validate_weights(base_weights))
    if drop_indicator is None:
        return (weights[0], weights[1], weights[2], weights[3], weights[4])

    key = drop_indicator.strip().upper()
    if key not in _INDICATOR_INDEX:
        raise ValueError(
            f"Unknown indicator '{drop_indicator}'. Expected one of {tuple(_INDICATOR_INDEX)}."
        )

    weights[_INDICATOR_INDEX[key]] = 0.0
    remaining_sum = sum(weights)
    if remaining_sum <= 0.0:
        raise ValueError("Cannot drop the only non-zero indicator weight.")

    normed = [w / remaining_sum for w in weights]
    return (normed[0], normed[1], normed[2], normed[3], normed[4])


def summarize_runs(values: Sequence[float]) -> dict[str, float | int]:
    """Report n, mean, and sample standard deviation across repeated runs."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("values must not be empty.")
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": std,
    }


def paired_comparison(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    test: str = "ttest",
) -> dict[str, Any]:
    """Run a paired statistical test comparing two strategies on identical queries."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.size == 0 or a.size != b.size:
        raise ValueError("scores_a and scores_b must be non-empty and equal length.")
    if test not in {"ttest", "wilcoxon"}:
        raise ValueError("test must be 'ttest' or 'wilcoxon'.")

    diff = a - b
    mean_diff = float(np.mean(diff))
    if np.allclose(diff, 0.0):
        return {
            "test": test,
            "n": int(a.size),
            "mean_diff": 0.0,
            "statistic": 0.0,
            "p_value": 1.0,
        }

    if test == "ttest":
        stat, p_val = stats.ttest_rel(a, b)
    else:
        stat, p_val = stats.wilcoxon(a, b)

    return {
        "test": test,
        "n": int(a.size),
        "mean_diff": mean_diff,
        "statistic": float(stat) if math.isfinite(float(stat)) else None,
        "p_value": float(p_val) if math.isfinite(float(p_val)) else None,
    }


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _safe_mean(values: Sequence[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def evaluate_saved_predictions(
    predictions_path: str | Path,
    references_path: str | Path,
    evidence_labels_path: str | Path | None = None,
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, Any]:
    """Shared evaluation harness computing all metric groups from saved JSONL files."""
    predictions = _load_jsonl(predictions_path)
    references = _load_jsonl(references_path)
    ref_by_id = {str(r["example_id"]): r for r in references}

    evidence_labels: dict[str, list[str]] = {}
    if evidence_labels_path is not None:
        for row in _load_jsonl(evidence_labels_path):
            evidence_labels[str(row["example_id"])] = list(row.get("evidence_ids") or [])

    total = 0
    abstained_count = 0
    answerable_total = 0
    answerable_answered = 0
    unanswerable_total = 0
    unanswerable_abstained = 0

    em_all: list[float] = []
    f1_all: list[float] = []
    em_answered_answerable: list[float] = []
    f1_answered_answerable: list[float] = []
    support_rates: list[float] = []
    citation_valid_flags: list[float] = []

    retrieval_inputs: list[dict[str, Any]] = []
    retrieval_times: list[float] = []
    generation_times: list[float] = []
    total_times: list[float] = []
    round_counts: list[float] = []
    context_chars: list[float] = []

    for row in predictions:
        example_id = str(row["example_id"])
        if example_id not in ref_by_id:
            continue
        ref = ref_by_id[example_id]
        qr = QueryResult.model_validate(row["result"])

        total += 1
        is_answerable = bool(ref.get("is_answerable", True))
        gold_answers = list(ref.get("answers") or [])

        if qr.abstained:
            abstained_count += 1

        if is_answerable:
            answerable_total += 1
            if qr.abstained:
                em_all.append(0.0)
                f1_all.append(0.0)
            else:
                answerable_answered += 1
                em = exact_match_score(qr.answer, gold_answers)
                f1 = token_f1_score(qr.answer, gold_answers)
                em_all.append(em)
                f1_all.append(f1)
                em_answered_answerable.append(em)
                f1_answered_answerable.append(f1)
        else:
            unanswerable_total += 1
            if qr.abstained:
                unanswerable_abstained += 1

        grounding = evaluate_query_grounding(qr)
        citation_valid_flags.append(1.0 if grounding.citation_audit.is_valid else 0.0)
        if grounding.support is not None and grounding.support.support_rate is not None:
            support_rates.append(grounding.support.support_rate)

        relevant_ids = evidence_labels.get(example_id)
        if relevant_ids is None:
            relevant_ids = list(ref.get("evidence_ids") or [])
        retrieval_inputs.append({
            "query_id": example_id,
            "retrieved_ids": [ev.chunk_id for ev in qr.evidence],
            "relevant_ids": relevant_ids,
        })

        retrieval_times.append(qr.timings_ms.retrieval)
        generation_times.append(qr.timings_ms.generation)
        total_times.append(qr.timings_ms.total)
        round_counts.append(float(qr.retrieval_rounds))
        context_chars.append(float(sum(len(ev.text) for ev in qr.evidence)))

    retrieval_metrics = evaluate_retrieval(retrieval_inputs, k_values=k_values)
    abstention_rate = (abstained_count / total) if total else 0.0
    selective_risk = (
        1.0 - (sum(em_answered_answerable) / len(em_answered_answerable))
        if em_answered_answerable
        else None
    )

    metrics = {
        "num_examples": total,
        "retrieval": retrieval_metrics,
        "answer_quality": {
            "exact_match_answerable_all": _safe_mean(em_all),
            "token_f1_answerable_all": _safe_mean(f1_all),
            "exact_match_answered": _safe_mean(em_answered_answerable),
            "token_f1_answered": _safe_mean(f1_answered_answerable),
            "answerable_total": answerable_total,
            "answerable_answered": answerable_answered,
        },
        "reliability": {
            "abstention_rate": abstention_rate,
            "selective_risk": selective_risk,
            "answer_support_rate": _safe_mean(support_rates),
            "citation_valid_rate": _safe_mean(citation_valid_flags),
            "unanswerable_total": unanswerable_total,
            "unanswerable_abstention_rate": (
                unanswerable_abstained / unanswerable_total
                if unanswerable_total
                else None
            ),
        },
        "efficiency": {
            "mean_retrieval_rounds": _safe_mean(round_counts),
            "mean_context_chars": _safe_mean(context_chars),
        },
    }

    timings = {
        "retrieval_ms": {
            "mean": _safe_mean(retrieval_times),
            "p95": _percentile(retrieval_times, 95),
        },
        "generation_ms": {
            "mean": _safe_mean(generation_times),
            "p95": _percentile(generation_times, 95),
        },
        "total_ms": {
            "mean": _safe_mean(total_times),
            "p95": _percentile(total_times, 95),
        },
    }
    return {"metrics": metrics, "timings": timings}


def run_experiment(
    examples: Sequence[dict[str, Any]],
    strategy: RetrievalStrategy,
    retriever: SemanticRetriever,
    generator: Generator,
    config: ExperimentConfig,
    runs_dir: str | Path = EXPERIMENTS_RUNS_DIR,
    run_id: str | None = None,
    notes: str = "",
    k_values: Sequence[int] = (1, 3, 5),
) -> ExperimentRunSummary:
    """Execute one strategy across examples and save reproducible run artifacts."""
    created_at = datetime.now(timezone.utc).isoformat()
    if run_id is None:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "-", config.experiment_name).strip("-")
        run_id = f"{stamp}_{safe_name or strategy.name}"

    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save config and environment metadata for reproducibility.
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config.model_dump(), sort_keys=False),
        encoding="utf-8",
    )
    env_lines = [
        f"created_at: {created_at}",
        f"python: {sys.version.split()[0]}",
        f"platform: {platform.platform()}",
        f"random_seed: {config.random_seed}",
        f"strategy: {strategy.name}",
    ]
    (run_dir / "environment.txt").write_text("\n".join(env_lines) + "\n", encoding="utf-8")

    predictions_path = run_dir / "predictions.jsonl"
    evidence_path = run_dir / "retrieved_evidence.jsonl"
    references_path = run_dir / "references.jsonl"

    with (
        predictions_path.open("w", encoding="utf-8") as pred_f,
        evidence_path.open("w", encoding="utf-8") as ev_f,
        references_path.open("w", encoding="utf-8") as ref_f,
    ):
        for ex in examples:
            example_id = str(ex["example_id"])
            result = strategy.run(ex["question"], retriever, generator)

            json.dump(
                {"example_id": example_id, "result": result.model_dump()},
                pred_f,
                ensure_ascii=False,
            )
            pred_f.write("\n")

            json.dump(
                {
                    "example_id": example_id,
                    "strategy": result.strategy,
                    "chunk_ids": [item.chunk_id for item in result.evidence],
                    "scores": [item.score for item in result.evidence],
                    "ranks": [item.rank for item in result.evidence],
                },
                ev_f,
                ensure_ascii=False,
            )
            ev_f.write("\n")

            json.dump(
                {
                    "example_id": example_id,
                    "answers": list(ex.get("answers") or []),
                    "is_answerable": bool(ex.get("is_answerable", True)),
                    "evidence_ids": list(ex.get("evidence_ids") or []),
                },
                ref_f,
                ensure_ascii=False,
            )
            ref_f.write("\n")

    evaluation = evaluate_saved_predictions(
        predictions_path=predictions_path,
        references_path=references_path,
        k_values=k_values,
    )

    (run_dir / "metrics.json").write_text(
        json.dumps(evaluation["metrics"], indent=2),
        encoding="utf-8",
    )
    (run_dir / "timings.json").write_text(
        json.dumps(evaluation["timings"], indent=2),
        encoding="utf-8",
    )
    (run_dir / "notes.md").write_text(
        notes or f"# {config.experiment_name}\n\nStrategy: `{strategy.name}`\n",
        encoding="utf-8",
    )

    return ExperimentRunSummary(
        experiment_id=run_id,
        experiment_name=config.experiment_name,
        strategy=strategy.name,
        dataset=config.dataset,
        split=config.split,
        status="completed",
        created_at=created_at,
        run_dir=str(run_dir),
        num_examples=len(examples),
        metrics=evaluation["metrics"],
        timings=evaluation["timings"],
    )
