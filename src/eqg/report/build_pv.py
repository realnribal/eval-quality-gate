from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from eqg.gate.runner import CampaignReport


def render_pv_html(report: CampaignReport) -> str:
    template_dir = Path(__file__).parent
    env = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=select_autoescape(["html"]),
    )
    template = env.get_template("pv_template.html")
    return template.render(report=report)


def write_pv_html(report: CampaignReport, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_pv_html(report), encoding="utf-8")
    return output_path
