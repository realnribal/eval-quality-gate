from pathlib import Path

from eqg.corpus.curation import (
    CorpusDocument,
    curate_corpus,
    render_curation_report,
    save_curation_outputs,
)


def test_curate_exact_and_near_duplicates() -> None:
    docs = [
        CorpusDocument(
            doc_id="F2417",
            title="Droit au compte bancaire",
            content="En cas de refus d'ouverture de compte, la banque remet une attestation.",
        ),
        CorpusDocument(
            doc_id="F2417-DUP",
            title="Droit au compte bancaire (copie)",
            content="  En cas de refus d'ouverture de compte, la banque remet une attestation. ",
        ),
        CorpusDocument(
            doc_id="F2417-NEAR",
            title="Droit au compte bancaire",
            content=(
                "En cas de refus d'ouverture de compte, la banque remet une attestation "
                "écrite au demandeur."
            ),
        ),
    ]

    result = curate_corpus(docs, near_dup_threshold=0.75)

    assert result.total_raw == 3
    assert result.total_curated == 1
    assert [d.doc_id for d in result.documents] == ["F2417"]
    kinds = [i.kind for i in result.issues]
    assert "exact_duplicate" in kinds
    assert "near_duplicate" in kinds


def test_detect_numeric_inconsistency() -> None:
    docs = [
        CorpusDocument(
            doc_id="F2417-A",
            title="Droit au compte bancaire : délai de désignation",
            content="La Banque de France désigne un établissement sous un délai de 15 jours.",
        ),
        CorpusDocument(
            doc_id="F2417-B",
            title="Droit au compte bancaire : délai de désignation",
            content="La Banque de France désigne un établissement sous un délai de 30 jours.",
        ),
    ]

    result = curate_corpus(docs, near_dup_threshold=0.98, topic_sim_threshold=0.30)

    assert result.total_curated == 2
    inconsistencies = [i for i in result.issues if i.kind == "inconsistency"]
    assert len(inconsistencies) == 1
    assert "jours" in inconsistencies[0].detail


def test_save_curation_outputs(tmp_path: Path) -> None:
    docs = [
        CorpusDocument(doc_id="D1", title="Titre 1", content="Texte 1"),
        CorpusDocument(doc_id="D2", title="Titre 2", content="Texte 1"),
    ]
    result = curate_corpus(docs)
    json_out = tmp_path / "curated.json"
    md_out = tmp_path / "curation.md"

    save_curation_outputs(result, "Service-Public Test", json_out, md_out)

    assert json_out.exists()
    md_content = render_curation_report(result, "Service-Public Test")
    assert "Doublons exacts écartés" in md_content
    assert "D2" in md_content
