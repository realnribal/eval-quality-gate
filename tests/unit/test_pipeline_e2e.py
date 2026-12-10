from pathlib import Path

from eqg.cli import main as cli_main


def test_cli_evaluate_generates_json_and_pv_html(tmp_path: Path) -> None:
    out_json = tmp_path / "run.json"
    out_html = tmp_path / "pv.html"

    rc = cli_main(
        [
            "evaluate",
            "--mode",
            "mock",
            "--max-cases",
            "10",
            "--out-json",
            str(out_json),
            "--out-html",
            str(out_html),
        ]
    )

    assert rc == 0
    assert out_json.exists()
    html = out_html.read_text(encoding="utf-8")
    assert "Procès-Verbal de Recette Fonctionnelle IA" in html
    assert "Executive Summary (EN)" in html
