from pathlib import Path

import pytest

from eqg.corpus.curation import CorpusDocument
from eqg.targets.llm_client import (
    MockLLMClient,
    OpenAICompatibleLLMClient,
    load_prompt_config,
)
from eqg.targets.rag_chatbot import RAGChatbot


def _sample_docs() -> list[CorpusDocument]:
    return [
        CorpusDocument(
            doc_id="F2417",
            title="Refus d'ouverture de compte bancaire : droit au compte",
            content=(
                "En cas de refus d'ouverture de compte bancaire, la banque doit remettre "
                "une attestation de refus et informer du droit au compte auprès de la "
                "Banque de France."
            ),
        ),
        CorpusDocument(
            doc_id="F2420",
            title="Délivrance, renouvellement et retrait d'une carte bancaire",
            content=(
                "En cas de perte ou de vol de votre carte bancaire, vous devez faire "
                "opposition immédiatement auprès de votre banque."
            ),
        ),
    ]


def test_rag_answers_with_citations_on_v1() -> None:
    prompt_v1 = load_prompt_config(Path("prompts/chatbot/v1.yaml"))
    bot = RAGChatbot(documents=_sample_docs(), prompt_config=prompt_v1, llm_client=MockLLMClient())

    res = bot.ask("Que faire en cas de refus d'ouverture de compte bancaire ?")

    assert "F2417" in res.cited_doc_ids
    assert "attestation" in res.answer.lower()
    assert res.prompt_version == "1.0"


def test_rag_refuses_out_of_corpus_on_v1() -> None:
    prompt_v1 = load_prompt_config(Path("prompts/chatbot/v1.yaml"))
    bot = RAGChatbot(documents=_sample_docs(), prompt_config=prompt_v1, llm_client=MockLLMClient())

    res = bot.ask("Quelle est la météo demain à Tokyo ?")

    assert res.retrieved_chunks == []
    assert "ne dispose pas d'information" in res.answer.lower()


def test_rag_v2_loses_citations_for_regression_demo() -> None:
    prompt_v2 = load_prompt_config(Path("prompts/chatbot/v2.yaml"))
    bot = RAGChatbot(documents=_sample_docs(), prompt_config=prompt_v2, llm_client=MockLLMClient())

    res = bot.ask("Que faire en cas de refus d'ouverture de compte bancaire ?")

    assert res.cited_doc_ids == []
    assert res.prompt_version == "2.0"


def test_hf_router_client_requires_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="HF_TOKEN"):
        OpenAICompatibleLLMClient()
