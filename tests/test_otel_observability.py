import json
from pathlib import Path

from eqg.cli import main
from eqg.gate.runner import run_evaluation_campaign
from eqg.observability.otel import resolve_otlp_config


def test_otel_traces_exported_with_consistent_tree_and_workers(tmp_path: Path) -> None:
    trace_path = tmp_path / "traces.jsonl"
    report = run_evaluation_campaign(
        mode="mock",
        max_cases=3,
        workers=2,
        trace_file=trace_path,
    )
    assert report.decision.verdict == "GO"
    assert trace_path.exists()

    spans = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    names = [s["name"] for s in spans]
    assert names.count("eqg.campaign") == 1
    assert names.count("eqg.case") == 3
    assert names.count("eqg.target.ask") == 3
    assert names.count("eqg.judge.score") == 3

    trace_ids = {s["trace_id"] for s in spans}
    assert len(trace_ids) == 1

    root = next(s for s in spans if s["name"] == "eqg.campaign")
    assert root["parent_span_id"] is None
    assert root["attributes"]["eqg.gate.verdict"] == "GO"
    assert root["attributes"]["eqg.total_cases"] == 3

    for case_span in (s for s in spans if s["name"] == "eqg.case"):
        assert case_span["parent_span_id"] == root["span_id"]


def test_langfuse_otlp_resolution(monkeypatch) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

    cfg = resolve_otlp_config()
    assert cfg is not None
    endpoint, headers = cfg
    assert endpoint == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    assert headers["Authorization"].startswith("Basic ")


def test_cli_trace_out_flag(tmp_path: Path) -> None:
    out_json = tmp_path / "rep.json"
    out_html = tmp_path / "pv.html"
    out_trace = tmp_path / "cli_traces.jsonl"
    rc = main(
        [
            "evaluate",
            "--mode",
            "mock",
            "--max-cases",
            "2",
            "--trace-out",
            str(out_trace),
            "--out-json",
            str(out_json),
            "--out-html",
            str(out_html),
        ]
    )
    assert rc == 0
    assert out_trace.exists()
