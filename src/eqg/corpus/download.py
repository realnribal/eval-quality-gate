import json
from datetime import date
from pathlib import Path
from urllib.parse import quote

import httpx

from eqg.corpus.curation import CorpusDocument, curate_corpus, save_curation_outputs

HF_DATASET = "AgentPublic/service-public"
THEME_ARGENT = "Argent - Impôts - Consommation"
HF_FILTER_URL = "https://datasets-server.huggingface.co/filter"


def parse_hf_rows(rows: list[dict], max_docs: int = 50) -> list[CorpusDocument]:
    grouped: dict[str, dict] = {}
    for entry in rows:
        row = entry.get("row", entry)
        doc_id = str(row.get("doc_id") or "").strip()
        title = str(row.get("title") or "").strip()
        text = str(
            row.get("chunk_text") or row.get("text") or row.get("content") or ""
        ).strip()
        if not doc_id or not title or not text:
            continue

        if doc_id not in grouped:
            if len(grouped) >= max_docs:
                continue
            default_url = f"https://www.service-public.fr/particuliers/vosdroits/{doc_id}"
            grouped[doc_id] = {
                "doc_id": doc_id,
                "title": title,
                "theme": str(row.get("theme") or THEME_ARGENT),
                "url": str(row.get("url") or default_url),
                "chunks": [],
            }
        chunk_idx = int(row.get("chunk_index") or len(grouped[doc_id]["chunks"]))
        existing_texts = {t for _, t in grouped[doc_id]["chunks"]}
        if text not in existing_texts:
            grouped[doc_id]["chunks"].append((chunk_idx, text))

    documents: list[CorpusDocument] = []
    for item in grouped.values():
        ordered_chunks = [t for _, t in sorted(item["chunks"], key=lambda pair: pair[0])]
        documents.append(
            CorpusDocument(
                doc_id=item["doc_id"],
                title=item["title"],
                theme=item["theme"],
                url=item["url"],
                content="\n\n".join(ordered_chunks),
            )
        )
    return documents


def fetch_service_public_argent(
    limit_rows: int = 400,
    max_docs: int = 50,
    timeout: float = 30.0,
) -> list[CorpusDocument]:
    where_clause = quote(f'"theme"=\'{THEME_ARGENT}\'', safe="")
    rows: list[dict] = []
    offset = 0
    page_size = 100

    with httpx.Client(timeout=timeout) as client:
        while offset < limit_rows:
            length = min(page_size, limit_rows - offset)
            url = (
                f"{HF_FILTER_URL}?dataset={HF_DATASET}&config=latest&split=train"
                f"&where={where_clause}&offset={offset}&length={length}"
            )
            response = client.get(url)
            response.raise_for_status()
            batch = response.json().get("rows", [])
            if not batch:
                break
            rows.extend(batch)
            offset += len(batch)

    return parse_hf_rows(rows, max_docs=max_docs)


def run_ingestion(
    raw_dir: Path = Path("data/raw"),
    curated_path: Path = Path("data/curated/corpus_argent.json"),
    report_path: Path = Path("reports/curation.md"),
    max_docs: int = 50,
) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    docs = fetch_service_public_argent(limit_rows=400, max_docs=max_docs)
    raw_snapshot = raw_dir / "service_public_argent_raw.json"
    raw_snapshot.write_text(
        json.dumps([d.model_dump() for d in docs], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    result = curate_corpus(docs)
    source_label = (
        f"Service-Public.gouv.fr / DILA (miroir {HF_DATASET}, thème Argent, "
        f"extrait le {date.today().isoformat()})"
    )
    save_curation_outputs(result, source_label, curated_path, report_path)
    print(
        f"Extraction terminée : {result.total_raw} fiches brutes -> "
        f"{result.total_curated} fiches retenues ({len(result.issues)} anomalies détectées)."
    )


if __name__ == "__main__":
    run_ingestion()
