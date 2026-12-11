"""Générateur de rapport HTML comparatif multi-modèles (Qualité vs Latence vs Coût)."""

from html import escape
from pathlib import Path

from eqg.gate.runner import CampaignReport


def _badge_html(verdict: str, label: str) -> str:
    colors = {
        "GO": ("#065f46", "#d1fae5"),
        "GO_WITH_RESERVES": ("#92400e", "#fef3c7"),
        "NO_GO": ("#991b1b", "#fee2e2"),
    }
    fg, bg = colors.get(verdict, ("#1f2937", "#e5e7eb"))
    return (
        f'<span style="background:{bg};color:{fg};padding:4px 10px;'
        f'border-radius:999px;font-weight:700;font-size:12px;">{escape(label)}</span>'
    )


def write_compare_html(reports: list[CampaignReport], out_html: Path) -> Path:
    rows = []
    for r in reports:
        m = r.metrics
        tokens = getattr(r, "total_prompt_tokens", 0) + getattr(r, "total_completion_tokens", 0)
        cost = getattr(r, "estimated_cost_usd", 0.0)
        rows.append(
            f"<tr>"
            f"<td><strong>{escape(r.chat_model)}</strong><br>"
            f"<small style='color:#64748b'>Juge : {escape(r.judge_model)}</small></td>"
            f"<td>{escape(r.prompt_version)}</td>"
            f"<td>{_badge_html(r.decision.verdict, r.decision.label_fr)}</td>"
            f"<td>{m.get('faithfulness', 0.0) * 100:.1f} %</td>"
            f"<td>{m.get('completeness', 0.0) * 100:.1f} %</td>"
            f"<td>{m.get('citation_accuracy', 0.0) * 100:.1f} %</td>"
            f"<td>{r.hallucination_rate * 100:.1f} %</td>"
            f"<td>{r.latency_p50_ms:.0f} ms / {r.latency_p95_ms:.0f} ms</td>"
            f"<td>{tokens:,}</td>"
            f"<td><strong>${cost:.4f}</strong></td>"
            f"</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <title>eval-quality-gate — Benchmark Multi-Modèles &amp; FinOps</title>
  <style>
    body {{
      font-family: system-ui, -apple-system, sans-serif;
      background: #f8fafc;
      color: #0f172a;
      margin: 32px;
    }}
    h1 {{ margin-bottom: 4px; }}
    .sub {{ color: #475569; margin-bottom: 24px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: #fff;
      border-radius: 10px;
      overflow: hidden;
      box-shadow: 0 1px 3px rgba(0, 0, 0, .08);
    }}
    th, td {{
      padding: 12px 14px;
      text-align: left;
      border-bottom: 1px solid #e2e8f0;
      font-size: 14px;
    }}
    th {{ background: #0f172a; color: #f8fafc; font-weight: 600; }}
    tr:hover {{ background: #f1f5f9; }}
  </style>
</head>
<body>
  <h1>Benchmark Multi-Modèles &amp; FinOps</h1>
  <p class="sub">
    Comparaison Qualité, Latence (P50 / P95) et Coût estimé ({len(reports)} campagnes).
  </p>
  <table>
    <thead>
      <tr>
        <th>Modèle Chatbot</th>
        <th>Prompt</th>
        <th>Décision</th>
        <th>Fidélité</th>
        <th>Exhaustivité</th>
        <th>Citations</th>
        <th>Hallucinations</th>
        <th>Latence P50 / P95</th>
        <th>Tokens</th>
        <th>Coût estimé</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows)}
    </tbody>
  </table>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html
