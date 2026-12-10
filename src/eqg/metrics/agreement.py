import math

from pydantic import BaseModel
from sklearn.metrics import cohen_kappa_score, confusion_matrix


class AgreementReport(BaseModel):
    n_samples: int
    raw_agreement: float
    quadratic_kappa: float
    interpretation: str
    confusion_matrix: list[list[int]]


def interpret_landis_koch(kappa: float) -> str:
    if kappa < 0.20:
        return "faible"
    if kappa <= 0.40:
        return "passable"
    if kappa <= 0.60:
        return "modéré"
    if kappa <= 0.80:
        return "bon"
    return "très bon"


def compute_kappa_agreement(
    judge_scores: list[int],
    human_scores: list[int],
) -> AgreementReport:
    if len(judge_scores) != len(human_scores) or not judge_scores:
        raise ValueError(
            "Les listes judge_scores et human_scores doivent avoir la même taille > 0."
        )

    n = len(judge_scores)
    exact_matches = sum(1 for j, h in zip(judge_scores, human_scores, strict=True) if j == h)
    raw_acc = round(exact_matches / n, 4)

    matrix = confusion_matrix(human_scores, judge_scores, labels=[0, 1, 2]).tolist()

    if len(set(judge_scores) | set(human_scores)) == 1:
        kappa = 1.0
    else:
        raw_kappa = float(
            cohen_kappa_score(
                human_scores,
                judge_scores,
                labels=[0, 1, 2],
                weights="quadratic",
            )
        )
        kappa = (
            1.0
            if (math.isnan(raw_kappa) and raw_acc == 1.0)
            else (0.0 if math.isnan(raw_kappa) else round(raw_kappa, 4))
        )

    return AgreementReport(
        n_samples=n,
        raw_agreement=raw_acc,
        quadratic_kappa=kappa,
        interpretation=interpret_landis_koch(kappa),
        confusion_matrix=matrix,
    )
