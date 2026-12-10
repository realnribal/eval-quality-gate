from pathlib import Path

from eqg.corpus.curation import CurationResult
from eqg.datasets.versioning import load_recette_dataset


def test_recette_v1_has_60_cases_and_valid_corpus_references() -> None:
    loaded = load_recette_dataset(Path("datasets/recette_v1.yaml"))
    curated = CurationResult.model_validate_json(
        Path("data/curated/corpus_argent.json").read_text(encoding="utf-8")
    )
    known_doc_ids = {d.doc_id for d in curated.documents}

    assert len(loaded.dataset.cases) == 60
    assert loaded.atelier_cases_count() == 15
    assert loaded.summary_by_type() == {
        "nominal": 25,
        "cas_limite": 12,
        "ambigu": 6,
        "hors_corpus": 8,
        "multi_tours": 4,
        "familier": 5,
    }

    for case in loaded.dataset.cases:
        for src in case.sources_attendues:
            assert src.doc_id in known_doc_ids, (
                f"{case.id} référence {src.doc_id} absent du corpus curé"
            )
