"""Evaluation against an AI-audited reference set, without external metrics deps."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable


LABELS = ["stylized_core", "hybrid", "not_stylized", "uncertain"]


def _label(value: Any) -> str:
    if hasattr(value, "value"):
        value = value.value
    text = str(value or "uncertain")
    return text if text in LABELS else "uncertain"


def _reference_label(record: dict) -> str:
    audit = record.get("codex_audit")
    if isinstance(audit, dict) and audit.get("label"):
        return _label(audit["label"])
    return _label(record.get("label"))


def _decision(record: dict) -> dict:
    if isinstance(record.get("decision"), dict):
        return record["decision"]
    candidate = record.get("candidate_judging")
    if isinstance(candidate, dict) and isinstance(candidate.get("decision"), dict):
        return candidate["decision"]
    return record


def _prediction_label(record: dict | None) -> str:
    if record is None:
        return "uncertain"
    return _label(_decision(record).get("label"))


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0:
        return None
    return 2 * precision * recall / (precision + recall)


def _binary_metrics(
    aligned: list[tuple[dict, dict | None]],
    positive_labels: set[str],
) -> dict[str, int | float | None]:
    eligible = [
        pair for pair in aligned if _reference_label(pair[0]) != "uncertain"
    ]
    tp = fp = fn = 0
    for reference, prediction in eligible:
        expected = _reference_label(reference) in positive_labels
        predicted = _prediction_label(prediction) in positive_labels
        tp += int(expected and predicted)
        fp += int(not expected and predicted)
        fn += int(expected and not predicted)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return {
        "support": len(eligible),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
    }


def _judge_metadata(record: dict | None) -> tuple[str | None, str | None, bool | None]:
    if record is None:
        return None, None, None
    decision = _decision(record)
    judge_a = record.get("judge_a_label")
    judge_b = record.get("judge_b_label")
    if judge_a is None and isinstance(decision.get("judge_a"), dict):
        judge_a = decision["judge_a"].get("label")
    if judge_b is None and isinstance(decision.get("judge_b"), dict):
        judge_b = decision["judge_b"].get("label")

    if "adjudicated" in record:
        adjudicated: bool | None = bool(record["adjudicated"])
    elif "adjudication" in decision:
        adjudicated = decision.get("adjudication") is not None
    else:
        adjudicated = None
    return (
        _label(judge_a) if judge_a is not None else None,
        _label(judge_b) if judge_b is not None else None,
        adjudicated,
    )


def _core_report(aligned: list[tuple[dict, dict | None]]) -> dict[str, Any]:
    confusion = {
        expected: {predicted: 0 for predicted in LABELS} for expected in LABELS
    }
    predicted_distribution: Counter[str] = Counter()
    reference_distribution: Counter[str] = Counter()
    covered = 0
    judge_equal = judge_total = adjudicated = adjudication_total = 0

    for reference, prediction in aligned:
        expected = _reference_label(reference)
        predicted = _prediction_label(prediction)
        confusion[expected][predicted] += 1
        reference_distribution[expected] += 1
        predicted_distribution[predicted] += 1
        covered += int(predicted != "uncertain")
        judge_a, judge_b, was_adjudicated = _judge_metadata(prediction)
        if judge_a is not None and judge_b is not None:
            judge_total += 1
            judge_equal += int(judge_a == judge_b)
        if was_adjudicated is not None:
            adjudication_total += 1
            adjudicated += int(was_adjudicated)

    class_metrics: dict[str, dict[str, float | int | None]] = {}
    for label in LABELS:
        tp = confusion[label][label]
        predicted_positive = sum(confusion[row][label] for row in LABELS)
        actual_positive = sum(confusion[label].values())
        precision = _ratio(tp, predicted_positive)
        recall = _ratio(tp, actual_positive)
        class_metrics[label] = {
            "support": actual_positive,
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
        }

    return {
        "support": len(aligned),
        "confusion_matrix": confusion,
        "class_metrics": class_metrics,
        "coverage": _ratio(covered, len(aligned)),
        "judge_agreement": _ratio(judge_equal, judge_total),
        "adjudication_rate": _ratio(adjudicated, adjudication_total),
        "reference_distribution": {
            label: reference_distribution[label] for label in LABELS
        },
        "prediction_distribution": {
            label: predicted_distribution[label] for label in LABELS
        },
        "selected_views": {
            "stylized_core": _binary_metrics(aligned, {"stylized_core"}),
            "stylized_core_plus_hybrid": _binary_metrics(
                aligned,
                {"stylized_core", "hybrid"},
            ),
        },
    }


def _year_bucket(year: Any) -> str:
    try:
        value = int(year)
    except (TypeError, ValueError):
        return "unknown"
    if value <= 2018:
        return "2015-2018"
    if value <= 2022:
        return "2019-2022"
    return "2023-present"


def evaluate(
    reference_labels: Iterable[dict],
    predictions: Iterable[dict],
) -> dict[str, Any]:
    """Compare predictions with AI-audited labels and expose abstention rates."""
    references = list(reference_labels)
    prediction_by_doi = {
        str(record.get("doi", "")).strip().lower(): record
        for record in predictions
    }
    aligned = [
        (
            reference,
            prediction_by_doi.get(str(reference.get("doi", "")).strip().lower()),
        )
        for reference in references
    ]
    report = _core_report(aligned)

    group_keys = {
        "journal": lambda record: str(record.get("_journal", "unknown")),
        "year_bucket": lambda record: _year_bucket(record.get("_year")),
        "rule_family": lambda record: str(record.get("_rule_family", "legacy")),
    }
    grouped_output: dict[str, dict[str, Any]] = {}
    for dimension, key_fn in group_keys.items():
        grouped: dict[str, list[tuple[dict, dict | None]]] = defaultdict(list)
        for pair in aligned:
            grouped[key_fn(pair[0])].append(pair)
        grouped_output[dimension] = {}
        for key in sorted(grouped):
            group_report = _core_report(grouped[key])
            group_report["low_support"] = group_report["support"] < 10
            grouped_output[dimension][key] = group_report
    report["groups"] = grouped_output
    report["reference_kind"] = "independent_ai_audit_not_human_gold"
    return report
