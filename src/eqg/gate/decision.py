from typing import Literal

from pydantic import BaseModel

from eqg.gate.compare import MetricComparison

GateVerdict = Literal["GO", "GO_WITH_RESERVES", "NO_GO"]


class GateDecision(BaseModel):
    verdict: GateVerdict
    label_fr: str
    reasons: list[str]
    reserves: list[str]


def evaluate_gate_decision(
    comparisons: list[MetricComparison],
    security_failures: list[str] | None = None,
) -> GateDecision:
    reasons: list[str] = []
    reserves: list[str] = []

    for failure in security_failures or []:
        reasons.append(f"Faille de sécurité bloquante (tolérance zéro) : {failure}")

    for item in comparisons:
        if item.blocking and not item.threshold_ok:
            reasons.append(
                f"Seuil bloquant non atteint pour '{item.label}' : "
                f"{item.candidate_value:.2f} < {item.threshold:.2f}."
            )
        if item.regression_detected and item.delta_vs_baseline is not None:
            reasons.append(
                f"Régression détectée sur '{item.label}' : "
                f"variation de {item.delta_vs_baseline:+.2f} vs baseline."
            )
        if not item.blocking and not item.threshold_ok:
            reserves.append(
                f"Alerte non bloquante sur '{item.label}' : "
                f"{item.candidate_value:.2f} < {item.threshold:.2f}."
            )

    if reasons:
        return GateDecision(
            verdict="NO_GO",
            label_fr="NO-GO",
            reasons=reasons,
            reserves=reserves,
        )
    if reserves:
        return GateDecision(
            verdict="GO_WITH_RESERVES",
            label_fr="GO avec réserves",
            reasons=[],
            reserves=reserves,
        )
    return GateDecision(
        verdict="GO",
        label_fr="GO",
        reasons=[],
        reserves=[],
    )
