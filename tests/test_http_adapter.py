import pytest

from eqg.cli import main
from eqg.gate.runner import run_evaluation_campaign
from eqg.targets.http_adapter import DemoRAGServer
from eqg.targets.rag_chatbot import RAGChatbot


def test_http_mode_requires_target_url() -> None:
    with pytest.raises(ValueError, match="target-url"):
        run_evaluation_campaign(mode="http")


def test_http_blackbox_campaign_against_demo_server(tmp_path) -> None:
    bot = RAGChatbot.from_curated_file()
    server = DemoRAGServer(bot=bot, host="127.0.0.1", port=0).start()
    try:
        out_json = tmp_path / "http_report.json"
        out_html = tmp_path / "http_pv.html"
        rc = main(
            [
                "evaluate",
                "--mode",
                "http",
                "--target-url",
                server.url,
                "--max-cases",
                "5",
                "--workers",
                "2",
                "--out-json",
                str(out_json),
                "--out-html",
                str(out_html),
            ]
        )
        assert rc == 0
        assert out_json.exists() and out_html.exists()
        content = out_json.read_text(encoding="utf-8")
        assert '"mode": "http"' in content
        assert '"prompt_version": "external-http"' in content
    finally:
        server.stop()
