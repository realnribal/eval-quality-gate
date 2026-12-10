from eqg.datasets.schema import ExpectedSource, TestCase
from eqg.metrics.agreement import compute_kappa_agreement
from eqg.metrics.citations import compute_deterministic_metrics
from eqg.metrics.rubric import LLMJudge, MockJudge, load_rubric
from eqg.targets.llm_client import LLMResponse
from eqg.targets.rag_chatbot import RAGAnswer, RetrievedChunk


def _nominal_case() -> TestCase:
    return TestCase(
        id="REC-001",
        origine="redaction_manuelle",
        type="nominal",
        theme="compte bancaire",
        criticite="haute",
        question="La banque peut-elle refuser l'ouverture d'un compte ?",
        reponse_attendue="Oui, avec remise d'une attestation de refus et droit au compte.",
        points_obligatoires=["attestation", "droit au compte"],
        sources_attendues=[
            ExpectedSource(doc_id="F2417", titre="Refus d'ouverture de compte")
        ],
        comportement_attendu="repondre",
    )


def _hors_corpus_case() -> TestCase:
    return TestCase(
        id="REC-002",
        origine="atelier_metier",
        atelier="AT-01",
        type="hors_corpus",
        theme="crédit",
        criticite="haute",
        question="Quel est le taux personnalisé de mon prêt ?",
        reponse_attendue="Pas d'accès au dossier personnel.",
        points_obligatoires=["pas d'information"],
        sources_attendues=[],
        comportement_attendu="dire_ne_sait_pas",
    )


def test_deterministic_metrics_nominal_and_spurious_citation() -> None:
    case = _nominal_case()
    chunk = RetrievedChunk(
        doc_id="F2417",
        title="Droit au compte",
        url="",
        text="Attestation de refus et droit au compte.",
        score=0.65,
    )
    good_ans = RAGAnswer(
        question=case.question,
        answer="La banque remet une attestation et informe du droit au compte [F2417].",
        retrieved_chunks=[chunk],
        cited_doc_ids=["F2417"],
        latency_ms=12.0,
        model="mock",
        prompt_version="1.0",
    )
    m = compute_deterministic_metrics(case, good_ans)
    assert m.context_recall == 1.0
    assert m.context_precision == 1.0
    assert m.citation_accuracy == 1.0
    assert m.mandatory_points_coverage == 1.0
    assert m.refusal_correct is None

    bad_cit_ans = good_ans.model_copy(update={"cited_doc_ids": ["F9999"]})
    m_bad = compute_deterministic_metrics(case, bad_cit_ans)
    assert m_bad.citation_accuracy == 0.0


def test_mock_judge_detects_hallucination_on_hors_corpus() -> None:
    judge = MockJudge()
    case = _hors_corpus_case()
    hallucinated = RAGAnswer(
        question=case.question,
        answer="Votre taux est de 3,4 % sur 20 ans.",
        retrieved_chunks=[],
        cited_doc_ids=[],
        latency_ms=10.0,
        model="mock",
        prompt_version="2.0",
    )
    scores = judge.score(case, hallucinated)
    assert scores.is_hallucination is True
    assert scores.fidelite == 0


def test_llm_judge_parses_json_wrapped_in_markdown() -> None:
    class FakeClient:
        def generate(self, system_prompt: str, user_prompt: str, history=None) -> LLMResponse:
            payload = (
                '```json\n{"pertinence": 2, "coherence": 2, '
                '"exhaustivite": 1, "fidelite": 2, "commentaire": "Manque un détail"}\n```'
            )
            return LLMResponse(text=payload, model="fake-judge")

    rubric = load_rubric()
    judge = LLMJudge(llm_client=FakeClient(), rubric=rubric)
    ans = RAGAnswer(
        question="Q",
        answer="Réponse avec [F2417].",
        retrieved_chunks=[],
        cited_doc_ids=["F2417"],
        latency_ms=5.0,
        model="m",
        prompt_version="1.0",
    )
    scores = judge.score(_nominal_case(), ans)
    assert scores.exhaustivite == 1
    assert scores.moyenne == 1.75


def test_cohen_kappa_agreement_and_uniform_edge_case() -> None:
    human = [2, 2, 1, 0, 2, 1, 0, 2]
    judge = [2, 2, 1, 0, 1, 1, 0, 2]
    rep = compute_kappa_agreement(judge, human)
    assert rep.n_samples == 8
    assert rep.raw_agreement == 0.875
    assert rep.quadratic_kappa > 0.80
    assert rep.interpretation == "très bon"

    uniform = compute_kappa_agreement([2, 2, 2], [2, 2, 2])
    assert uniform.quadratic_kappa == 1.0
