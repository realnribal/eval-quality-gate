import hashlib
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class CorpusDocument(BaseModel):
    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    theme: str = Field(default="Argent")
    url: str = Field(default="")
    content: str = Field(min_length=1)


class CurationIssue(BaseModel):
    kind: Literal["exact_duplicate", "near_duplicate", "inconsistency"]
    doc_id_a: str
    doc_id_b: str
    detail: str
    decision: str


class CurationResult(BaseModel):
    total_raw: int
    total_curated: int
    documents: list[CorpusDocument]
    issues: list[CurationIssue]


_NUM_UNIT_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s*(jours?|mois|ans?|années?|euros?|€|%|heures?)\b",
    flags=re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _normalize_unit(unit: str) -> str:
    u = unit.lower()
    if u in {"euro", "euros", "€"}:
        return "euros"
    if u in {"jour", "jours"}:
        return "jours"
    if u in {"an", "ans", "année", "années", "annee", "annees"}:
        return "ans"
    if u in {"heure", "heures"}:
        return "heures"
    return u


def extract_numeric_claims(text: str) -> dict[str, set[str]]:
    claims: dict[str, set[str]] = {}
    for value, raw_unit in _NUM_UNIT_RE.findall(text):
        unit = _normalize_unit(raw_unit)
        claims.setdefault(unit, set()).add(value.replace(",", "."))
    return claims


def curate_corpus(
    docs: list[CorpusDocument],
    near_dup_threshold: float = 0.85,
    topic_sim_threshold: float = 0.35,
) -> CurationResult:
    issues: list[CurationIssue] = []
    seen_hashes: dict[str, str] = {}
    after_exact: list[CorpusDocument] = []

    for doc in docs:
        digest = _text_sha256(doc.content)
        if digest in seen_hashes:
            kept_id = seen_hashes[digest]
            issues.append(
                CurationIssue(
                    kind="exact_duplicate",
                    doc_id_a=kept_id,
                    doc_id_b=doc.doc_id,
                    detail="Contenu textuel strictement identique après normalisation.",
                    decision=f"Écarté (doublon exact de {kept_id})",
                )
            )
        else:
            seen_hashes[digest] = doc.doc_id
            after_exact.append(doc)

    if len(after_exact) <= 1:
        return CurationResult(
            total_raw=len(docs),
            total_curated=len(after_exact),
            documents=after_exact,
            issues=issues,
        )

    texts = [f"{d.title} {d.content}" for d in after_exact]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(texts)
    sim_matrix = cosine_similarity(tfidf_matrix)

    discarded_indices: set[int] = set()
    for i in range(len(after_exact)):
        if i in discarded_indices:
            continue
        for j in range(i + 1, len(after_exact)):
            if j in discarded_indices:
                continue
            sim = float(sim_matrix[i, j])
            if sim >= near_dup_threshold:
                discarded_indices.add(j)
                issues.append(
                    CurationIssue(
                        kind="near_duplicate",
                        doc_id_a=after_exact[i].doc_id,
                        doc_id_b=after_exact[j].doc_id,
                        detail=f"Similarité textuelle élevée ({sim:.2f} >= {near_dup_threshold}).",
                        decision=f"Écarté (quasi-doublon de {after_exact[i].doc_id})",
                    )
                )

    kept_indices = [idx for idx in range(len(after_exact)) if idx not in discarded_indices]
    kept_docs = [after_exact[idx] for idx in kept_indices]

    claims_per_doc = [extract_numeric_claims(d.content) for d in kept_docs]
    for pos_a in range(len(kept_docs)):
        for pos_b in range(pos_a + 1, len(kept_docs)):
            orig_a = kept_indices[pos_a]
            orig_b = kept_indices[pos_b]
            same_title = normalize_text(kept_docs[pos_a].title) == normalize_text(
                kept_docs[pos_b].title
            )
            sim = float(sim_matrix[orig_a, orig_b])
            if not (same_title or sim >= topic_sim_threshold):
                continue

            common_units = set(claims_per_doc[pos_a]).intersection(claims_per_doc[pos_b])
            for unit in sorted(common_units):
                vals_a = claims_per_doc[pos_a][unit]
                vals_b = claims_per_doc[pos_b][unit]
                if vals_a != vals_b:
                    issues.append(
                        CurationIssue(
                            kind="inconsistency",
                            doc_id_a=kept_docs[pos_a].doc_id,
                            doc_id_b=kept_docs[pos_b].doc_id,
                            detail=(
                                f"Valeurs divergentes en '{unit}' sur un sujet proche "
                                f"(sim={sim:.2f}) : {sorted(vals_a)} vs {sorted(vals_b)}."
                            ),
                            decision="Conservé avec alerte — arbitrage métier requis",
                        )
                    )

    return CurationResult(
        total_raw=len(docs),
        total_curated=len(kept_docs),
        documents=kept_docs,
        issues=issues,
    )


def render_curation_report(result: CurationResult, source_label: str) -> str:
    exact_count = sum(1 for i in result.issues if i.kind == "exact_duplicate")
    near_count = sum(1 for i in result.issues if i.kind == "near_duplicate")
    incons_count = sum(1 for i in result.issues if i.kind == "inconsistency")

    lines = [
        "# Rapport de curation du corpus avant indexation",
        "",
        f"- **Source** : {source_label}",
        f"- **Documents bruts analysés** : {result.total_raw}",
        f"- **Documents retenus pour l'indexation** : {result.total_curated}",
        f"- **Doublons exacts écartés** : {exact_count}",
        f"- **Quasi-doublons écartés** : {near_count}",
        f"- **Incohérences potentielles signalées** : {incons_count}",
        "",
        "## Journal des anomalies et décisions",
        "",
    ]

    if not result.issues:
        lines.append("Aucune redondance ni incohérence détectée.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Type | Doc référence | Doc comparé | Détail | Décision |",
            "|---|---|---|---|---|",
        ]
    )
    kind_labels = {
        "exact_duplicate": "Doublon exact",
        "near_duplicate": "Quasi-doublon",
        "inconsistency": "Incohérence",
    }
    for issue in result.issues:
        lines.append(
            f"| {kind_labels[issue.kind]} | `{issue.doc_id_a}` | `{issue.doc_id_b}` "
            f"| {issue.detail} | {issue.decision} |"
        )
    return "\n".join(lines) + "\n"


def save_curation_outputs(
    result: CurationResult,
    source_label: str,
    curated_json_path: Path,
    report_md_path: Path,
) -> None:
    curated_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    curated_json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    report_md_path.write_text(render_curation_report(result, source_label), encoding="utf-8")
