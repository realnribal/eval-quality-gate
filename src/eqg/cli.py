import argparse
import sys
from pathlib import Path

from eqg.datasets.squash_export import export_to_squash_csv
from eqg.gate.runner import CampaignReport, run_evaluation_campaign
from eqg.report.build_compare import write_compare_html
from eqg.report.build_pv import write_pv_html
from eqg.targets.http_adapter import DemoRAGServer
from eqg.targets.llm_client import MockLLMClient, OpenAICompatibleLLMClient
from eqg.targets.rag_chatbot import RAGChatbot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eqg", description="eval-quality-gate CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Exécuter une campagne de recette RAG ou sécurité")
    p_eval.add_argument("--dataset", type=Path, default=Path("datasets/recette_v1.yaml"))
    p_eval.add_argument("--prompt", type=Path, default=Path("prompts/chatbot/v1.yaml"))
    p_eval.add_argument("--baseline", type=Path, default=None)
    p_eval.add_argument("--mode", choices=["mock", "hf", "http"], default="mock")
    p_eval.add_argument("--target-url", type=str, default=None)
    p_eval.add_argument("--target-token", type=str, default=None)
    p_eval.add_argument("--judge-mode", choices=["auto", "mock", "hf"], default="auto")
    p_eval.add_argument("--max-cases", type=int, default=None)
    p_eval.add_argument("--workers", type=int, default=1)
    p_eval.add_argument("--trace-out", type=Path, default=None)
    p_eval.add_argument("--out-json", type=Path, default=Path("reports/candidate.json"))
    p_eval.add_argument("--out-html", type=Path, default=Path("reports/pv/index.html"))
    p_eval.add_argument("--fail-on-nogo", action="store_true")

    p_sq = sub.add_parser("export-squash", help="Exporter les 60 cas au format Squash TM CSV")
    p_sq.add_argument("--out", type=Path, default=Path("reports/squash_recette_v1.csv"))

    p_rep = sub.add_parser("report", help="Régénérer le PV HTML depuis un JSON existant")
    p_rep.add_argument("--in-json", type=Path, required=True)
    p_rep.add_argument("--out-html", type=Path, default=Path("reports/pv/index.html"))

    p_srv = sub.add_parser("serve-demo", help="Démarrer un endpoint REST local de démonstration")
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--prompt", type=Path, default=Path("prompts/chatbot/v4.yaml"))
    p_srv.add_argument("--mode", choices=["mock", "hf"], default="mock")

    p_cmp = sub.add_parser("compare", help="Générer un tableau HTML comparatif multi-modèles")
    p_cmp.add_argument("--reports", type=Path, nargs="+", required=True)
    p_cmp.add_argument("--out-html", type=Path, default=Path("reports/pv/compare.html"))

    args = parser.parse_args(argv)

    if args.command == "serve-demo":
        client = OpenAICompatibleLLMClient() if args.mode == "hf" else MockLLMClient()
        bot = RAGChatbot.from_curated_file(prompt_path=args.prompt, llm_client=client)
        srv = DemoRAGServer(bot=bot, host=args.host, port=args.port).start()
        print(f"Serveur RAG REST prêt sur {srv.url} (Ctrl+C pour arrêter)")
        try:
            srv._thread.join()
        except KeyboardInterrupt:
            srv.stop()
        return 0

    if args.command == "export-squash":
        out = export_to_squash_csv(output_csv=args.out)
        print(f"Export Squash TM généré : {out}")
        return 0

    if args.command == "compare":
        reps = [
            CampaignReport.model_validate_json(p.read_text(encoding="utf-8")) for p in args.reports
        ]
        out = write_compare_html(reps, args.out_html)
        print(f"Comparatif HTML généré : {out} ({len(reps)} campagnes)")
        return 0

    if args.command == "report":
        rep = CampaignReport.model_validate_json(args.in_json.read_text(encoding="utf-8"))
        out = write_pv_html(rep, args.out_html)
        print(f"PV HTML généré : {out} ({rep.decision.label_fr})")
        return 0

    report = run_evaluation_campaign(
        dataset_path=args.dataset,
        prompt_path=args.prompt,
        baseline_path=args.baseline,
        mode=args.mode,
        max_cases=args.max_cases,
        workers=args.workers,
        target_url=args.target_url,
        target_token=args.target_token,
        judge_mode=args.judge_mode,
        trace_file=args.trace_out,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    write_pv_html(report, args.out_html)
    print(f"Décision : {report.decision.label_fr} | JSON : {args.out_json} | PV : {args.out_html}")
    if args.fail_on_nogo and report.decision.verdict == "NO_GO":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
