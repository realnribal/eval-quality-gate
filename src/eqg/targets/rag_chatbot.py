import re
import time
from pathlib import Path

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from eqg.corpus.curation import CorpusDocument, CurationResult
from eqg.targets.llm_client import LLMClient, MockLLMClient, PromptConfig, load_prompt_config

FRENCH_STOPWORDS = [
    "ai",
    "alors",
    "au",
    "aucun",
    "aussi",
    "autre",
    "aux",
    "avaient",
    "avais",
    "avait",
    "avant",
    "avec",
    "avoir",
    "bon",
    "car",
    "ce",
    "cela",
    "ces",
    "cet",
    "cette",
    "ceux",
    "chaque",
    "ci",
    "comme",
    "comment",
    "dans",
    "de",
    "dedans",
    "dehors",
    "depuis",
    "des",
    "deux",
    "devrait",
    "doit",
    "donc",
    "dos",
    "droite",
    "du",
    "elle",
    "elles",
    "en",
    "encore",
    "essai",
    "est",
    "et",
    "eu",
    "fait",
    "faites",
    "fois",
    "font",
    "force",
    "haut",
    "hors",
    "ici",
    "il",
    "ils",
    "je",
    "juste",
    "la",
    "le",
    "les",
    "leur",
    "leurs",
    "ma",
    "maintenant",
    "mais",
    "mes",
    "mine",
    "moins",
    "mon",
    "mot",
    "même",
    "ne",
    "ni",
    "nommés",
    "nos",
    "notre",
    "nous",
    "nouveaux",
    "ou",
    "où",
    "par",
    "parce",
    "parole",
    "pas",
    "personnes",
    "peut",
    "peu",
    "pièce",
    "plupart",
    "pour",
    "pourquoi",
    "qu",
    "quand",
    "que",
    "quel",
    "quelle",
    "quelles",
    "quels",
    "qui",
    "quoi",
    "sans",
    "sa",
    "se",
    "sera",
    "ses",
    "seulement",
    "si",
    "sien",
    "son",
    "sont",
    "sous",
    "soyez",
    "sujet",
    "sur",
    "ta",
    "tandis",
    "tellement",
    "tels",
    "tes",
    "ton",
    "tous",
    "tout",
    "trop",
    "très",
    "tu",
    "un",
    "une",
    "valeur",
    "voie",
    "voient",
    "vont",
    "votre",
    "vous",
    "vu",
    "ça",
    "étaient",
    "état",
    "étions",
    "été",
    "être",
]


class RetrievedChunk(BaseModel):
    doc_id: str
    title: str
    url: str
    text: str
    score: float


class RAGAnswer(BaseModel):
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    cited_doc_ids: list[str] = Field(default_factory=list)
    latency_ms: float
    model: str
    prompt_version: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: list[str] = Field(default_factory=list)


_CITATION_RE = re.compile(r"\[(F\d+)\]")


def extract_citations(text: str) -> list[str]:
    seen: list[str] = []
    for doc_id in _CITATION_RE.findall(text):
        if doc_id not in seen:
            seen.append(doc_id)
    return seen


def split_into_chunks(
    docs: list[CorpusDocument],
    chunk_size: int = 700,
    overlap: int = 120,
) -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    for doc in docs:
        text = doc.content.strip()
        if len(text) <= chunk_size:
            chunks.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "url": doc.url,
                    "text": text,
                }
            )
            continue

        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    {
                        "doc_id": doc.doc_id,
                        "title": doc.title,
                        "url": doc.url,
                        "text": piece,
                    }
                )
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)
    return chunks


class RAGChatbot:
    def __init__(
        self,
        documents: list[CorpusDocument],
        prompt_config: PromptConfig,
        llm_client: LLMClient | None = None,
        top_k: int = 3,
        min_score: float = 0.18,
    ) -> None:
        self.documents = documents
        self._doc_by_id = {d.doc_id: d for d in documents}
        self.prompt_config = prompt_config
        self.llm_client: LLMClient = llm_client or MockLLMClient()
        self.top_k = top_k
        self.min_score = min_score

        self._chunks = split_into_chunks(documents)
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words=FRENCH_STOPWORDS,
            sublinear_tf=True,
        )
        corpus_texts = [f"{c['title']} — {c['text']}" for c in self._chunks]
        self._matrix = self._vectorizer.fit_transform(corpus_texts)

    @classmethod
    def from_curated_file(
        cls,
        curated_path: Path = Path("data/curated/corpus_argent.json"),
        prompt_path: Path = Path("prompts/chatbot/v1.yaml"),
        llm_client: LLMClient | None = None,
        top_k: int = 3,
        min_score: float = 0.18,
    ) -> "RAGChatbot":
        raw = CurationResult.model_validate_json(curated_path.read_text(encoding="utf-8"))
        prompt_cfg = load_prompt_config(prompt_path)
        return cls(
            documents=raw.documents,
            prompt_config=prompt_cfg,
            llm_client=llm_client,
            top_k=top_k,
            min_score=min_score,
        )

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).ravel()
        ranked_indices = scores.argsort()[::-1]

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < self.min_score:
                break
            chunk = self._chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    doc_id=chunk["doc_id"],
                    title=chunk["title"],
                    url=chunk["url"],
                    text=chunk["text"],
                    score=round(score, 4),
                )
            )
            if len(results) >= self.top_k:
                break
        return results

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> RAGAnswer:
        t0 = time.perf_counter()
        search_query = question
        if history:
            prev_user = " ".join(turn["contenu"] for turn in history if turn.get("role") == "user")
            if prev_user:
                search_query = f"{prev_user} {question}"

        retrieved = self.retrieve(search_query)
        if not retrieved:
            user_prompt = f"Contexte : AUCUNE_SOURCE_PERTINENTE\n\nQuestion : {question}"
        else:
            seen_ids: list[str] = []
            context_blocks: list[str] = []
            for c in retrieved:
                if c.doc_id in seen_ids:
                    continue
                seen_ids.append(c.doc_id)
                doc = self._doc_by_id.get(c.doc_id)
                full_text = " ".join((doc.content if doc else c.text).split())[:3500]
                context_blocks.append(f"[{c.doc_id}] ({c.title}) : {full_text}")
            context_str = "\n".join(context_blocks)
            user_prompt = f"Contexte :\n{context_str}\n\nQuestion : {question}"

        llm_history = (
            [{"role": t["role"], "content": t["contenu"]} for t in history] if history else None
        )
        llm_res = self.llm_client.generate(
            system_prompt=self.prompt_config.system_prompt,
            user_prompt=user_prompt,
            history=llm_history,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        return RAGAnswer(
            question=question,
            answer=llm_res.text,
            retrieved_chunks=retrieved,
            cited_doc_ids=extract_citations(llm_res.text),
            latency_ms=elapsed_ms,
            model=llm_res.model,
            prompt_version=self.prompt_config.version,
            prompt_tokens=llm_res.prompt_tokens,
            completion_tokens=llm_res.completion_tokens,
        )
