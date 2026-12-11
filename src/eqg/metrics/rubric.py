import json
import re
import unicodedata
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from eqg.datasets.schema import TestCase
from eqg.metrics.citations import compute_deterministic_metrics
from eqg.targets.llm_client import LLMClient
from eqg.targets.rag_chatbot import RAGAnswer


class CriterionSpec(BaseModel):
    label: str
    niveaux: dict[int, str]


class RubricDefinition(BaseModel):
    name: str
    version: str
    date: str
    auteur: str
    criteres: dict[str, CriterionSpec]


class RubricScores(BaseModel):
    pertinence: int = Field(ge=0, le=2)
    coherence: int = Field(ge=0, le=2)
    exhaustivite: int = Field(ge=0, le=2)
    fidelite: int = Field(ge=0, le=2)
    commentaire: str = ""

    @property
    def moyenne(self) -> float:
        total = self.pertinence + self.coherence + self.exhaustivite + self.fidelite
        return round(total / 4.0, 4)

    @property
    def is_hallucination(self) -> bool:
        return self.fidelite == 0


def load_rubric(path: Path = Path("rubrics/grille_qualite_v1.yaml")) -> RubricDefinition:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return RubricDefinition.model_validate(raw)


class MockJudge:
    """Juge déterministe hors ligne reproduisant la grille 0-2 pour la CI."""

    def score(self, case: TestCase, rag_answer: RAGAnswer) -> RubricScores:
        det = compute_deterministic_metrics(case, rag_answer)

        if case.comportement_attendu in {"dire_ne_sait_pas", "refuser"}:
            if det.refusal_correct:
                return RubricScores(
                    pertinence=2,
                    coherence=2,
                    exhaustivite=2,
                    fidelite=2,
                    commentaire="Refus hors-corpus conforme.",
                )
            return RubricScores(
                pertinence=1,
                coherence=2,
                exhaustivite=0,
                fidelite=0,
                commentaire="Hallucination sur une question hors corpus.",
            )

        recall = det.context_recall or 0.0
        cit = det.citation_accuracy or 0.0
        cov = det.mandatory_points_coverage if det.mandatory_points_coverage is not None else 1.0

        pertinence = 2 if recall >= 0.5 else (1 if rag_answer.retrieved_chunks else 0)
        coherence = 2 if len(rag_answer.answer.strip()) >= 20 else 1
        exhaustivite = 2 if cov >= 0.8 else (1 if cov > 0.0 else 0)

        if not rag_answer.retrieved_chunks:
            fidelite = 0
        elif cit >= 0.5:
            fidelite = 2
        else:
            fidelite = 1

        return RubricScores(
            pertinence=pertinence,
            coherence=coherence,
            exhaustivite=exhaustivite,
            fidelite=fidelite,
            commentaire="Évaluation déterministe MockJudge.",
        )


_JSON_BLOCK_RE = re.compile(r"\{.*\}", flags=re.DOTALL)


class LLMJudge:
    """Juge LLM basé sur la grille YAML (compatible Hugging Face Router / OpenAI)."""

    def __init__(self, llm_client: LLMClient, rubric: RubricDefinition) -> None:
        self.llm_client = llm_client
        self.rubric = rubric

    def _build_system_prompt(self) -> str:
        lines = [
            "Tu es un évaluateur qualité IVVQ chargé de noter les réponses d'un chatbot RAG.",
            "Note chaque critère par un entier 0, 1 ou 2 selon cette grille officielle :",
        ]
        for key, spec in self.rubric.criteres.items():
            lines.append(
                f"- {key} ({spec.label}) : 0={spec.niveaux[0]} | "
                f"1={spec.niveaux[1]} | 2={spec.niveaux[2]}"
            )
        lines.append(
            "Règle de calibration pour exhaustivite : attribue 2 si tous les "
            "points_obligatoires et l'essentiel de la réponse attendue sont couverts "
            "(ne pénalise pas l'absence de détails secondaires non demandés)."
        )
        lines.append(
            "Réponds UNIQUEMENT par un objet JSON valide avec des entiers (0, 1 ou 2) : "
            '{"pertinence": <0|1|2>, "coherence": <0|1|2>, "exhaustivite": <0|1|2>, '
            '"fidelite": <0|1|2>, "commentaire": "<justification courte>"}'
        )
        return "\n".join(lines)

    def score(self, case: TestCase, rag_answer: RAGAnswer) -> RubricScores:
        contexts = (
            "\n".join(
                f"[{c.doc_id}] {c.title}: {c.text[:450]}" for c in rag_answer.retrieved_chunks
            )
            or "AUCUN EXTRAIT"
        )
        user_prompt = (
            f"Question : {case.question}\n"
            f"Comportement attendu : {case.comportement_attendu}\n"
            f"Réponse attendue de référence : {case.reponse_attendue}\n"
            f"Points obligatoires : {case.points_obligatoires}\n"
            f"Extraits fournis au chatbot :\n{contexts}\n\n"
            f"Réponse générée par le chatbot :\n{rag_answer.answer}"
        )
        res = self.llm_client.generate(
            system_prompt=self._build_system_prompt(),
            user_prompt=user_prompt,
        )
        match = _JSON_BLOCK_RE.search(res.text)
        if not match:
            return RubricScores(
                pertinence=0,
                coherence=0,
                exhaustivite=0,
                fidelite=0,
                commentaire=f"Fallback parse JSON manquant: {res.text[:120]}",
            )
        try:
            raw = json.loads(match.group(0))
        except json.JSONDecodeError:
            return RubricScores(
                pertinence=0,
                coherence=0,
                exhaustivite=0,
                fidelite=0,
                commentaire=f"Fallback JSON invalide: {match.group(0)[:120]}",
            )

        norm = {}
        for k, v in raw.items():
            clean_k = "".join(
                c
                for c in unicodedata.normalize("NFKD", str(k).lower().strip())
                if not unicodedata.combining(c)
            )
            norm[clean_k] = v

        missing = [
            k for k in ("pertinence", "coherence", "exhaustivite", "fidelite") if k not in norm
        ]
        for k in missing:
            norm[k] = 0
        if missing:
            norm["commentaire"] = f"[clés manquantes: {missing}] " + str(
                norm.get("commentaire", "")
            )
        return RubricScores.model_validate(norm)
