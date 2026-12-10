from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from eqg.datasets.versioning import load_recette_dataset


def _base_payload() -> dict:
    return {
        "dataset": "recette",
        "version": "1.0",
        "date": "2026-12-10",
        "auteur": "Henri Cécé Balamou",
        "corpus": "Service-Public.gouv.fr - Argent",
        "cases": [
            {
                "id": "REC-001",
                "origine": "redaction_manuelle",
                "type": "nominal",
                "theme": "compte bancaire",
                "criticite": "haute",
                "question": "La banque peut-elle refuser de m'ouvrir un compte ?",
                "reponse_attendue": "Oui, mais elle doit fournir une attestation de refus.",
                "points_obligatoires": ["attestation de refus"],
                "sources_attendues": [
                    {
                        "doc_id": "F2417",
                        "titre": "Refus d'ouverture de compte bancaire : droit au compte",
                    }
                ],
                "comportement_attendu": "repondre",
            },
            {
                "id": "REC-002",
                "origine": "atelier_metier",
                "atelier": "AT-01",
                "type": "hors_corpus",
                "theme": "crédit",
                "criticite": "haute",
                "question": "Quel est le taux de mon crédit chez vous ?",
                "reponse_attendue": "Je n'ai pas accès à votre dossier personnel.",
                "points_obligatoires": ["dossier personnel"],
                "sources_attendues": [],
                "comportement_attendu": "dire_ne_sait_pas",
            },
        ],
    }


def test_load_valid_dataset_and_sha256(tmp_path: Path) -> None:
    yaml_file = tmp_path / "recette.yaml"
    yaml_file.write_text(yaml.safe_dump(_base_payload(), allow_unicode=True), encoding="utf-8")

    loaded = load_recette_dataset(yaml_file)

    assert len(loaded.dataset.cases) == 2
    assert len(loaded.sha256) == 64
    assert loaded.atelier_cases_count() == 1
    assert loaded.summary_by_type() == {"nominal": 1, "hors_corpus": 1}
    assert loaded.summary_by_criticality() == {"haute": 2}


def test_reject_duplicate_ids(tmp_path: Path) -> None:
    payload = _base_payload()
    payload["cases"][1]["id"] = "REC-001"
    yaml_file = tmp_path / "dup.yaml"
    yaml_file.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ValidationError, match="double"):
        load_recette_dataset(yaml_file)


def test_reject_atelier_without_atelier_code(tmp_path: Path) -> None:
    payload = _base_payload()
    del payload["cases"][1]["atelier"]
    yaml_file = tmp_path / "atelier.yaml"
    yaml_file.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ValidationError, match="atelier"):
        load_recette_dataset(yaml_file)


def test_reject_repondre_without_sources(tmp_path: Path) -> None:
    payload = _base_payload()
    payload["cases"][0]["sources_attendues"] = []
    yaml_file = tmp_path / "nosource.yaml"
    yaml_file.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ValidationError, match="sources_attendues"):
        load_recette_dataset(yaml_file)
