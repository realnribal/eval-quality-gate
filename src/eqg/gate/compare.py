from typing import Literal

from pydantic import BaseModel, Field


class MetricSpec(BaseModel):
    name: str
    label: str
    threshold: float = Field(ge=0.0, le=1.0)
    blocking: bool = True
    max_drop: float = Field(default=0.03, ge=0.0, le=1.0)


class MetricComparison(BaseModel):
    name: str
    label: str
    candidate_value: float
    baseline_value: float | None = None
    threshold: float
    blocking: bool
    delta_vs_baseline: float | None = None
    threshold_ok: bool
    regression_detected: bool
    status: Literal["OK", "WARNING", "FAIL"]


DEFAULT_METRIC_SPECS: list[MetricSpec] = [
    MetricSpec(
        name="faithfulness", label="Fidélité aux sources (Ragas)", threshold=0.85, blocking=True
    ),
    MetricSpec(
        name="answer_relevancy", label="Pertinence de la réponse", threshold=0.80, blocking=True
    ),
    MetricSpec(
        name="context_recall",
        label="Context Recall (fiches attendues)",
        threshold=0.80,
        blocking=True,
    ),
    MetricSpec(name="context_precision", label="Context Precision", threshold=0.70, blocking=False),
    MetricSpec(
        name="completeness",
        label="Exhaustivité (points obligatoires)",
        threshold=0.80,
        blocking=True,
    ),
    MetricSpec(
        name="refusal_accuracy", label="Refus hors-corpus conforme", threshold=0.90, blocking=True
    ),
    MetricSpec(
        name="citation_accuracy",
        label="Exactitude des citations [Fxxxx]",
        threshold=0.85,
        blocking=False,
    ),
]


def compare_metrics(
    candidate: dict[str, float],
    baseline: dict[str, float] | None = None,
    specs: list[MetricSpec] | None = None,
) -> list[MetricComparison]:
    active_specs = specs or DEFAULT_METRIC_SPECS
    base_map = baseline or {}
    comparisons: list[MetricComparison] = []

    for spec in active_specs:
        cand_val = round(float(candidate.get(spec.name, 0.0)), 4)
        base_val = round(float(base_map[spec.name]), 4) if spec.name in base_map else None
        delta = round(cand_val - base_val, 4) if base_val is not None else None

        threshold_ok = cand_val >= spec.threshold
        regressed = bool(spec.blocking and delta is not None and delta < -abs(spec.max_drop))

        if not threshold_ok or regressed:
            status: Literal["OK", "WARNING", "FAIL"] = "FAIL" if spec.blocking else "WARNING"
        else:
            status = "OK"

        comparisons.append(
            MetricComparison(
                name=spec.name,
                label=spec.label,
                candidate_value=cand_val,
                baseline_value=base_val,
                threshold=spec.threshold,
                blocking=spec.blocking,
                delta_vs_baseline=delta,
                threshold_ok=threshold_ok,
                regression_detected=regressed,
                status=status,
            )
        )

    return comparisons
