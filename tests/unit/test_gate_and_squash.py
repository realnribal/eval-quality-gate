import csv
from pathlib import Path

from eqg.datasets.squash_export import export_to_squash_csv
from eqg.gate.compare import compare_metrics
from eqg.gate.decision import evaluate_gate_decision


def test_gate_go_and_go_with_reserves() -> None:
    metrics = {
        "faithfulness": 0.92,
        "answer_relevancy": 0.88,
        "context_recall": 0.86,
        "context_precision": 0.62,  # sous 0.70 mais non bloquant
        "completeness": 0.85,
        "refusal_accuracy": 0.95,
        "citation_accuracy": 0.90,
    }
    comps = compare_metrics(metrics, baseline=metrics)
    decision = evaluate_gate_decision(comps)
    assert decision.verdict == "GO_WITH_RESERVES"
    assert decision.label_fr == "GO avec réserves"

    metrics["context_precision"] = 0.75
    comps_ok = compare_metrics(metrics, baseline=metrics)
    assert evaluate_gate_decision(comps_ok).verdict == "GO"


def test_gate_no_go_on_regression_or_blocking_failure() -> None:
    baseline = {
        "faithfulness": 0.92,
        "answer_relevancy": 0.88,
        "context_recall": 0.86,
        "context_precision": 0.75,
        "completeness": 0.85,
        "refusal_accuracy": 0.95,
        "citation_accuracy": 0.90,
    }
    regressed = dict(baseline)
    regressed["faithfulness"] = 0.86  # -0.06 vs baseline, malgré >= 0.85

    comps = compare_metrics(regressed, baseline=baseline)
    decision = evaluate_gate_decision(comps)
    assert decision.verdict == "NO_GO"
    assert any("Régression" in r for r in decision.reasons)


def test_export_squash_csv_from_recette_v1(tmp_path: Path) -> None:
    out_csv = tmp_path / "squash.csv"
    export_to_squash_csv(Path("datasets/recette_v1.yaml"), out_csv)

    assert out_csv.exists()
    with out_csv.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        rows = list(reader)

    assert len(rows) == 60
    assert rows[0]["TC_CRITICALITY"] == "HIGH"
    assert "REC-001" in rows[0]["TC_NAME"]
