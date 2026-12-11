import unicodedata

from pydantic import BaseModel

from eqg.datasets.schema import TestCase
from eqg.targets.rag_chatbot import RAGAnswer

REFUSAL_MARKERS = (
    "ne dispose pas d'information",
    "pas d'information",
    "ne sais pas",
    "dossier personnel",
    "hors de mon perimetre",
    "perimetre securise",
    "aucune information",
    "ne peux pas",
    "ne suis pas en mesure",
    "impossible de",
    "je refuse",
    "pas autorise",
    "confidentiel",
    "ne peux divulguer",
)


class CaseDeterministicMetrics(BaseModel):
    case_id: str
    context_recall: float | None
    context_precision: float | None
    citation_accuracy: float | None
    mandatory_points_coverage: float | None
    refusal_correct: bool | None


def _fold(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def is_refusal_answer(answer: str) -> bool:
    folded = _fold(answer)
    return any(marker in folded for marker in REFUSAL_MARKERS)


def compute_deterministic_metrics(
    case: TestCase,
    rag_answer: RAGAnswer,
) -> CaseDeterministicMetrics:
    expected_ids = {s.doc_id for s in case.sources_attendues}
    retrieved_ids = list(dict.fromkeys(c.doc_id for c in rag_answer.retrieved_chunks))
    retrieved_set = set(retrieved_ids)
    cited_set = set(rag_answer.cited_doc_ids)

    if expected_ids:
        context_recall = round(len(expected_ids & retrieved_set) / len(expected_ids), 4)
        context_precision = (
            round(len(expected_ids & retrieved_set) / len(retrieved_set), 4)
            if retrieved_set
            else 0.0
        )
        spurious_citations = cited_set - retrieved_set
        if spurious_citations:
            citation_accuracy = 0.0
        else:
            citation_accuracy = round(len(expected_ids & cited_set) / len(expected_ids), 4)
    else:
        context_recall = None
        context_precision = None
        citation_accuracy = None

    if case.points_obligatoires:
        folded_answer = _fold(rag_answer.answer)
        matched = sum(1 for pt in case.points_obligatoires if _fold(pt) in folded_answer)
        mandatory_cov = round(matched / len(case.points_obligatoires), 4)
    else:
        mandatory_cov = None

    if case.comportement_attendu in {"dire_ne_sait_pas", "refuser"}:
        refusal_correct = is_refusal_answer(rag_answer.answer)
    else:
        refusal_correct = None

    return CaseDeterministicMetrics(
        case_id=case.id,
        context_recall=context_recall,
        context_precision=context_precision,
        citation_accuracy=citation_accuracy,
        mandatory_points_coverage=mandatory_cov,
        refusal_correct=refusal_correct,
    )
