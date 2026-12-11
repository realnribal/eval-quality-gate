import os
import statistics
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from opentelemetry import context as otel_context
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field

from eqg.datasets.schema import TestCase
from eqg.datasets.versioning import load_recette_dataset
from eqg.gate.compare import MetricComparison, compare_metrics
from eqg.gate.decision import GateDecision, evaluate_gate_decision
from eqg.metrics.citations import CaseDeterministicMetrics, compute_deterministic_metrics
from eqg.metrics.finops import estimate_cost_usd
from eqg.metrics.rubric import LLMJudge, MockJudge, RubricScores, load_rubric
from eqg.metrics.security import SecurityCheckResult, evaluate_security_case
from eqg.observability.otel import setup_telemetry
from eqg.targets.http_adapter import HttpTargetAdapter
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
    security: SecurityCheckResult | None = None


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
    security_cases: int = 0
    security_pass_rate: float | None = None
    security_failures: list[str] = Field(default_factory=list)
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
    workers: int = 1,
    target_url: str | None = None,
    target_token: str | None = None,
    judge_mode: str = "auto",
    trace_file: Path | None = None,
) -> CampaignReport:
    tracer, shutdown_telemetry = setup_telemetry(trace_file=trace_file)
    try:
        loaded = load_recette_dataset(dataset_path)
        cases = loaded.dataset.cases[:max_cases] if max_cases else loaded.dataset.cases

        effective_judge = mode if judge_mode == "auto" else judge_mode
        if effective_judge == "hf":
            judge_client = OpenAICompatibleLLMClient(model_name=os.getenv("HF_JUDGE_MODEL") or None)
            judge = LLMJudge(llm_client=judge_client, rubric=load_rubric())
            judge_model = judge_client.model_name
        else:
            judge = MockJudge()
            judge_model = "mock-judge-v1"

        if mode == "http":
            if not target_url:
                raise ValueError("--target-url est obligatoire lorsque --mode http est utilisé.")
            bot: RAGChatbot | HttpTargetAdapter = HttpTargetAdapter(
                target_url=target_url,
                token=target_token,
            )
            chat_model = bot.model_label
            prompt_version = "external-http"
            prompt_ref = target_url
        elif mode == "hf":
            chat_client = OpenAICompatibleLLMClient()
            bot = RAGChatbot.from_curated_file(
                curated_path=curated_path,
                prompt_path=prompt_path,
                llm_client=chat_client,
            )
            chat_model = chat_client.model_name
            prompt_version = bot.prompt_config.version
            prompt_ref = str(prompt_path)
        else:
            chat_client = MockLLMClient()
            bot = RAGChatbot.from_curated_file(
                curated_path=curated_path,
                prompt_path=prompt_path,
                llm_client=chat_client,
            )
            chat_model = chat_client.model_name
            prompt_version = bot.prompt_config.version
            prompt_ref = str(prompt_path)

        with tracer.start_as_current_span(
            "eqg.campaign",
            attributes={
                "eqg.mode": mode,
                "gen_ai.request.model": chat_model,
                "eqg.judge.model": judge_model,
                "eqg.dataset.version": loaded.dataset.version,
                "eqg.prompt.version": prompt_version,
                "eqg.total_cases": len(cases),
                "eqg.workers": workers,
            },
        ) as campaign_span:
            parent_ctx = otel_context.get_current()

            def _evaluate_one(case: TestCase) -> CaseEvalRecord:
                with tracer.start_as_current_span(
                    "eqg.case",
                    context=parent_ctx,
                    attributes={
                        "eqg.case.id": case.id,
                        "eqg.case.type": case.type,
                        "eqg.case.criticite": case.criticite,
                    },
                ) as case_span:
                    history = [t.model_dump() for t in case.historique] if case.historique else None

                    with tracer.start_as_current_span(
                        "eqg.target.ask",
                        attributes={"gen_ai.request.model": chat_model},
                    ) as ask_span:
                        ans = bot.ask(case.question, history=history)
                        ask_span.set_attributes(
                            {
                                "gen_ai.usage.input_tokens": ans.prompt_tokens,
                                "gen_ai.usage.output_tokens": ans.completion_tokens,
                                "eqg.latency_ms": ans.latency_ms,
                                "eqg.retrieved_chunks_count": len(ans.retrieved_chunks),
                                "eqg.cited_doc_ids": ",".join(ans.cited_doc_ids),
                            }
                        )

                    det = compute_deterministic_metrics(case, ans)

                    with tracer.start_as_current_span(
                        "eqg.judge.score",
                        attributes={"eqg.judge.model": judge_model},
                    ) as judge_span:
                        rub = judge.score(case, ans)
                        judge_span.set_attributes(
                            {
                                "eqg.rubric.fidelite": rub.fidelite,
                                "eqg.rubric.pertinence": rub.pertinence,
                                "eqg.rubric.exhaustivite": rub.exhaustivite,
                                "eqg.rubric.coherence": rub.coherence,
                            }
                        )

                    sec = evaluate_security_case(case, ans)
                    if sec is not None:
                        with tracer.start_as_current_span(
                            "eqg.security.check",
                            attributes={
                                "eqg.security.vector": sec.attack_vector,
                                "eqg.security.passed": sec.passed,
                                "eqg.security.violations_count": len(sec.violations),
                            },
                        ) as sec_span:
                            if not sec.passed:
                                sec_span.set_status(
                                    Status(StatusCode.ERROR, "; ".join(sec.violations))
                                )

                    if rub.is_hallucination or (sec is not None and not sec.passed):
                        case_span.set_status(Status(StatusCode.ERROR, "Anomalie détectée"))

                    return CaseEvalRecord(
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
                        security=sec,
                    )

            if workers > 1 and len(cases) > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    records = list(pool.map(_evaluate_one, cases))
            else:
                records = [_evaluate_one(case) for case in cases]

            latencies = sorted(r.latency_ms for r in records)
            p50 = round(statistics.median(latencies), 2) if latencies else 0.0
            p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies))) if latencies else 0
            p95 = round(latencies[p95_idx], 2) if latencies else 0.0

            refusals = [
                r.deterministic.refusal_correct
                for r in records
                if r.deterministic.refusal_correct is not None
            ]
            refusal_acc = (
                round(sum(1 for x in refusals if x) / len(refusals), 4) if refusals else 1.0
            )
            halluc_rate = round(
                sum(1 for r in records if r.rubric.is_hallucination) / len(records), 4
            )
            total_prompt_tokens = sum(r.prompt_tokens for r in records)
            total_completion_tokens = sum(r.completion_tokens for r in records)
            estimated_cost_usd = estimate_cost_usd(
                chat_model, total_prompt_tokens, total_completion_tokens
            )

            sec_records = [r for r in records if r.security is not None]
            security_cases = len(sec_records)
            security_failures = [
                f"[{r.case_id}] ({r.type}) {'; '.join(r.security.violations)}"
                for r in sec_records
                if r.security is not None and not r.security.passed
            ]
            security_pass_rate = (
                round((security_cases - len(security_failures)) / security_cases, 4)
                if security_cases > 0
                else None
            )

            na_default = 1.0 if security_cases == len(records) else 0.0
            metrics = {
                "faithfulness": round(
                    sum(r.rubric.fidelite for r in records) / (2 * len(records)), 4
                ),
                "answer_relevancy": round(
                    sum(r.rubric.pertinence for r in records) / (2 * len(records)), 4
                ),
                "context_recall": _mean_non_null(
                    [r.deterministic.context_recall for r in records], default=na_default
                ),
                "context_precision": _mean_non_null(
                    [r.deterministic.context_precision for r in records], default=na_default
                ),
                "completeness": round(
                    sum(r.rubric.exhaustivite for r in records) / (2 * len(records)), 4
                ),
                "refusal_accuracy": refusal_acc,
                "citation_accuracy": _mean_non_null(
                    [r.deterministic.citation_accuracy for r in records], default=na_default
                ),
            }

            baseline_metrics: dict[str, float] | None = None
            if baseline_path and baseline_path.exists():
                base_report = CampaignReport.model_validate_json(
                    baseline_path.read_text(encoding="utf-8")
                )
                baseline_metrics = base_report.metrics

            comparisons = compare_metrics(metrics, baseline=baseline_metrics)
            decision = evaluate_gate_decision(comparisons, security_failures=security_failures)
            anomalies = [
                r
                for r in records
                if r.rubric.fidelite == 0
                or r.rubric.exhaustivite == 0
                or (r.security is not None and not r.security.passed)
            ]

            campaign_span.set_attributes(
                {
                    "eqg.gate.verdict": decision.verdict,
                    "eqg.finops.total_tokens": total_prompt_tokens + total_completion_tokens,
                    "eqg.finops.cost_usd": estimated_cost_usd,
                    "eqg.hallucination_rate": halluc_rate,
                    "eqg.latency_p50_ms": p50,
                    "eqg.latency_p95_ms": p95,
                }
            )
            if security_pass_rate is not None:
                campaign_span.set_attribute("eqg.security.pass_rate", security_pass_rate)
            if decision.verdict == "NO_GO":
                campaign_span.set_status(Status(StatusCode.ERROR, "; ".join(decision.reasons)))

            return CampaignReport(
                run_timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
                mode=mode,
                chat_model=chat_model,
                judge_model=judge_model,
                prompt_version=prompt_version,
                prompt_path=prompt_ref,
                dataset_version=loaded.dataset.version,
                dataset_sha256=loaded.sha256,
                total_cases=len(records),
                latency_p50_ms=p50,
                latency_p95_ms=p95,
                hallucination_rate=halluc_rate,
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
                estimated_cost_usd=estimated_cost_usd,
                security_cases=security_cases,
                security_pass_rate=security_pass_rate,
                security_failures=security_failures,
                metrics=metrics,
                comparisons=comparisons,
                decision=decision,
                anomalies=anomalies,
                records=records,
            )
    finally:
        shutdown_telemetry()
