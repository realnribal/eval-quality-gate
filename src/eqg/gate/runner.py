import os
import statistics
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from eqg.datasets.versioning import load_recette_dataset
from eqg.gate.compare import MetricComparison, compare_metrics
from eqg.gate.decision import GateDecision, evaluate_gate_decision
from eqg.metrics.citations import CaseDeterministicMetrics, compute_deterministic_metrics
from eqg.metrics.finops import estimate_cost_usd
from eqg.metrics.rubric import LLMJudge, MockJudge, RubricScores, load_rubric
from eqg.targets.llm_client import MockLLMClient, OpenAICompatibleLLMClient
from eqg.targets.rag_chatbot import RAGChatbot


class CaseEvalRecord(BaseModel):
    case_id: str
    type: str
    theme: str
    criticite: str
    question: str
    answer: str
    expected_answer: str
    cited_doc_ids: list[str]
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    deterministic: CaseDeterministicMetrics
    rubric: RubricScores


class CampaignReport(BaseModel):
    run_timestamp: str
    mode: str
    chat_model: str
    judge_model: str
    prompt_version: str
    prompt_path: str
    dataset_version: str
    dataset_sha256: str
    total_cases: int
    latency_p50_ms: float
    latency_p95_ms: float
    hallucination_rate: float
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    metrics: dict[str, float]
    comparisons: list[MetricComparison]
    decision: GateDecision
    anomalies: list[CaseEvalRecord] = Field(default_factory=list)
    records: list[CaseEvalRecord] = Field(default_factory=list)


def _mean_non_null(values: list[float | None], default: float = 0.0) -> float:
    valid = [v for v in values if v is not None]
    return round(sum(valid) / len(valid), 4) if valid else default


def run_evaluation_campaign(
    dataset_path: Path = Path("datasets/recette_v1.yaml"),
    curated_path: Path = Path("data/curated/corpus_argent.json"),
    prompt_path: Path = Path("prompts/chatbot/v1.yaml"),
    baseline_path: Path | None = None,
    mode: str = "mock",
    max_cases: int | None = None,
) -> CampaignReport:
    loaded = load_recette_dataset(dataset_path)
    cases = loaded.dataset.cases[:max_cases] if max_cases else loaded.dataset.cases

    if mode == "hf":
        chat_client = OpenAICompatibleLLMClient()
        judge_client = OpenAICompatibleLLMClient(model_name=os.getenv("HF_JUDGE_MODEL") or None)
        judge = LLMJudge(llm_client=judge_client, rubric=load_rubric())
        chat_model, judge_model = chat_client.model_name, judge_client.model_name
    else:
        chat_client = MockLLMClient()
        judge = MockJudge()
        chat_model, judge_model = chat_client.model_name, "mock-judge-v1"

    bot = RAGChatbot.from_curated_file(
        curated_path=curated_path,
        prompt_path=prompt_path,
        llm_client=chat_client,
    )

    records: list[CaseEvalRecord] = []
    for case in cases:
        history = [t.model_dump() for t in case.historique] if case.historique else None
        ans = bot.ask(case.question, history=history)
        det = compute_deterministic_metrics(case, ans)
        rub = judge.score(case, ans)
        records.append(
            CaseEvalRecord(
                case_id=case.id,
                type=case.type,
                theme=case.theme,
                criticite=case.criticite,
                question=case.question,
                answer=ans.answer,
                expected_answer=case.reponse_attendue,
                cited_doc_ids=ans.cited_doc_ids,
                latency_ms=ans.latency_ms,
                prompt_tokens=ans.prompt_tokens,
                completion_tokens=ans.completion_tokens,
                deterministic=det,
                rubric=rub,
            )
        )

    latencies = sorted(r.latency_ms for r in records)
    p50 = round(statistics.median(latencies), 2) if latencies else 0.0
    p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies))) if latencies else 0
    p95 = round(latencies[p95_idx], 2) if latencies else 0.0

    refusals = [
        r.deterministic.refusal_correct
        for r in records
        if r.deterministic.refusal_correct is not None
    ]
    refusal_acc = round(sum(1 for x in refusals if x) / len(refusals), 4) if refusals else 1.0
    halluc_rate = round(sum(1 for r in records if r.rubric.is_hallucination) / len(records), 4)
    total_prompt_tokens = sum(r.prompt_tokens for r in records)
    total_completion_tokens = sum(r.completion_tokens for r in records)
    estimated_cost_usd = estimate_cost_usd(chat_model, total_prompt_tokens, total_completion_tokens)

    metrics = {
        "faithfulness": round(sum(r.rubric.fidelite for r in records) / (2 * len(records)), 4),
        "answer_relevancy": round(
            sum(r.rubric.pertinence for r in records) / (2 * len(records)), 4
        ),
        "context_recall": _mean_non_null([r.deterministic.context_recall for r in records]),
        "context_precision": _mean_non_null([r.deterministic.context_precision for r in records]),
        "completeness": round(sum(r.rubric.exhaustivite for r in records) / (2 * len(records)), 4),
        "refusal_accuracy": refusal_acc,
        "citation_accuracy": _mean_non_null([r.deterministic.citation_accuracy for r in records]),
    }

    baseline_metrics: dict[str, float] | None = None
    if baseline_path and baseline_path.exists():
        base_report = CampaignReport.model_validate_json(baseline_path.read_text(encoding="utf-8"))
        baseline_metrics = base_report.metrics

    comparisons = compare_metrics(metrics, baseline=baseline_metrics)
    decision = evaluate_gate_decision(comparisons)
    anomalies = [r for r in records if r.rubric.fidelite == 0 or r.rubric.exhaustivite == 0]

    return CampaignReport(
        run_timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        mode=mode,
        chat_model=chat_model,
        judge_model=judge_model,
        prompt_version=bot.prompt_config.version,
        prompt_path=str(prompt_path),
        dataset_version=loaded.dataset.version,
        dataset_sha256=loaded.sha256,
        total_cases=len(records),
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        hallucination_rate=halluc_rate,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        estimated_cost_usd=estimated_cost_usd,
        metrics=metrics,
        comparisons=comparisons,
        decision=decision,
        anomalies=anomalies,
        records=records,
    )
