from eqg.corpus.download import parse_hf_rows


def test_parse_hf_rows_groups_chunks_by_doc_id() -> None:
    sample_rows = [
        {
            "row": {
                "doc_id": "F2417",
                "title": "Refus d'ouverture de compte bancaire : droit au compte",
                "theme": "Argent - Impôts - Consommation",
                "url": "https://www.service-public.fr/particuliers/vosdroits/F2417",
                "chunk_text": "Premier paragraphe sur l'attestation de refus.",
            }
        },
        {
            "row": {
                "doc_id": "F2417",
                "title": "Refus d'ouverture de compte bancaire : droit au compte",
                "theme": "Argent - Impôts - Consommation",
                "url": "https://www.service-public.fr/particuliers/vosdroits/F2417",
                "chunk_text": "Deuxième paragraphe sur la saisine de la Banque de France.",
            }
        },
        {
            "row": {
                "doc_id": "F2420",
                "title": "Carte bancaire",
                "theme": "Argent - Impôts - Consommation",
                "chunk_text": "Informations sur la carte bancaire.",
            }
        },
    ]

    docs = parse_hf_rows(sample_rows, max_docs=10)

    assert len(docs) == 2
    assert docs[0].doc_id == "F2417"
    assert "Premier paragraphe" in docs[0].content
    assert "Deuxième paragraphe" in docs[0].content
    assert docs[1].doc_id == "F2420"
