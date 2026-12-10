import csv
from pathlib import Path

from eqg.datasets.schema import TestCase
from eqg.datasets.versioning import load_recette_dataset

SQUASH_CRITICALITY_MAP = {
    "haute": "HIGH",
    "moyenne": "MEDIUM",
    "basse": "MINOR",
}


def build_squash_rows(cases: list[TestCase]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for case in cases:
        sources_txt = (
            ", ".join(f"{s.doc_id} ({s.titre})" for s in case.sources_attendues)
            or "Aucune (cas hors-corpus)"
        )
        points_txt = ", ".join(case.points_obligatoires) or "Aucun"
        history_txt = ""
        if case.historique:
            turns = " | ".join(f"{t.role}: {t.contenu}" for t in case.historique)
            history_txt = f"Historique : {turns}\n"

        rows.append(
            {
                "TC_NAME": f"{case.id} [{case.theme}] - {case.question[:70]}",
                "TC_CRITICALITY": SQUASH_CRITICALITY_MAP[case.criticite],
                "TC_DESCRIPTION": (
                    f"Thème : {case.theme} | Type : {case.type} | "
                    f"Origine : {case.origine} | Comportement : {case.comportement_attendu}"
                ),
                "TC_STEP_NB": "1",
                "TC_STEP_ACTION": f"{history_txt}Question posée au chatbot RAG : {case.question}",
                "TC_STEP_EXPECTED_RESULT": (
                    f"Réponse attendue : {case.reponse_attendue}\n"
                    f"Points obligatoires : {points_txt}\n"
                    f"Sources attendues : {sources_txt}"
                ),
                "TC_ATTRIBUTE_ORIGINE": case.origine,
                "TC_ATTRIBUTE_TYPE": case.type,
            }
        )
    return rows


def export_to_squash_csv(
    dataset_path: Path = Path("datasets/recette_v1.yaml"),
    output_csv: Path = Path("reports/squash_recette_v1.csv"),
) -> Path:
    loaded = load_recette_dataset(dataset_path)
    rows = build_squash_rows(loaded.dataset.cases)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "TC_NAME",
        "TC_CRITICALITY",
        "TC_DESCRIPTION",
        "TC_STEP_NB",
        "TC_STEP_ACTION",
        "TC_STEP_EXPECTED_RESULT",
        "TC_ATTRIBUTE_ORIGINE",
        "TC_ATTRIBUTE_TYPE",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    return output_csv
