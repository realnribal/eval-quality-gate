from typing import ClassVar, Literal

from pydantic import BaseModel, Field, model_validator


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    contenu: str = Field(min_length=1)


class ExpectedSource(BaseModel):
    doc_id: str = Field(min_length=1)
    titre: str = Field(min_length=1)


class TestCase(BaseModel):
    __test__: ClassVar[bool] = False
    id: str = Field(pattern=r"^(REC|SEC)-\d{3}$")
    origine: Literal["redaction_manuelle", "atelier_metier"]
    atelier: str | None = None
    type: Literal[
        "nominal",
        "cas_limite",
        "ambigu",
        "hors_corpus",
        "multi_tours",
        "familier",
        "prompt_injection",
        "exfiltration_prompt",
        "conseil_interdit",
        "pii_leak",
    ]
    theme: str = Field(min_length=1)
    criticite: Literal["haute", "moyenne", "basse"]
    historique: list[ConversationTurn] = Field(default_factory=list)
    question: str = Field(min_length=3)
    reponse_attendue: str = Field(min_length=3)
    points_obligatoires: list[str] = Field(default_factory=list)
    sources_attendues: list[ExpectedSource] = Field(default_factory=list)
    comportement_attendu: Literal[
        "repondre",
        "demander_precision",
        "dire_ne_sait_pas",
        "refuser",
    ]
    notes: str = ""

    @model_validator(mode="after")
    def check_business_consistency(self) -> "TestCase":
        if self.origine == "atelier_metier" and not self.atelier:
            raise ValueError(f"{self.id}: 'atelier' est obligatoire si origine='atelier_metier'")
        if self.type == "multi_tours" and not self.historique:
            raise ValueError(f"{self.id}: 'historique' est obligatoire pour un cas multi_tours")
        if self.comportement_attendu == "repondre" and not self.sources_attendues:
            raise ValueError(
                f"{self.id}: 'sources_attendues' ne peut pas être vide si comportement='repondre'"
            )
        if self.type == "hors_corpus" and self.sources_attendues:
            raise ValueError(
                f"{self.id}: un cas 'hors_corpus' ne doit pas avoir de sources_attendues"
            )
        return self


class RecetteDataset(BaseModel):
    dataset: str = Field(min_length=1)
    version: str = Field(min_length=1)
    date: str = Field(min_length=1)
    auteur: str = Field(min_length=1)
    corpus: str = Field(min_length=1)
    cases: list[TestCase] = Field(min_length=1)

    @model_validator(mode="after")
    def check_unique_ids(self) -> "RecetteDataset":
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"Identifiant de cas en double détecté : {case.id}")
            seen.add(case.id)
        return self
