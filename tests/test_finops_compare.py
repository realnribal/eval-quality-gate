from pathlib import Path

from eqg.gate.runner import run_evaluation_campaign
from eqg.metrics.finops import estimate_cost_usd
from eqg.report.build_compare import write_compare_html


def test_estimate_cost_usd() -> None:
    assert estimate_cost_usd("mock-rag-v1", 10_000, 5_000) == 0.0
    cost_8b = estimate_cost_usd("meta-llama/Llama-3.1-8B-Instruct", 1_000_000, 1_000_000)
    cost_70b = estimate_cost_usd("meta-llama/Llama-3.3-70B-Instruct", 1_000_000, 1_000_000)
    assert cost_70b > cost_8b > 0.0


def test_compare_html_generation(tmp_path: Path) -> None:
    r1 = run_evaluation_campaign(mode="mock", max_cases=3)
    assert r1.total_prompt_tokens > 0
    assert r1.total_completion_tokens > 0
    assert r1.estimated_cost_usd == 0.0

    out = write_compare_html([r1], tmp_path / "compare.html")
    content = out.read_text(encoding="utf-8")
    assert "Benchmark Multi-Modèles" in content
    assert r1.chat_model in content
