"""Adaptateur HTTP agnostique (boîte noire REST) et serveur de démonstration local."""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import httpx

from eqg.targets.rag_chatbot import RAGAnswer, RAGChatbot, RetrievedChunk, extract_citations


class HttpTargetAdapter:
    """Évalue n'importe quel chatbot ou agent externe exposé via une API REST JSON."""

    def __init__(
        self,
        target_url: str,
        token: str | None = None,
        timeout: float = 30.0,
        model_label: str | None = None,
    ) -> None:
        if not target_url.strip():
            raise ValueError("target_url est obligatoire en mode http.")
        self.target_url = target_url.strip()
        self.token = token if token is not None else os.getenv("EQG_TARGET_TOKEN")
        self.timeout = timeout
        parsed = urlparse(self.target_url)
        self.model_label = model_label or f"http://{parsed.netloc}{parsed.path}"

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> RAGAnswer:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        payload: dict[str, Any] = {
            "question": question,
            "history": history or [],
        }

        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(self.target_url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        answer = str(
            data.get("answer")
            or data.get("response")
            or data.get("output")
            or data.get("text")
            or ""
        ).strip()

        raw_chunks = data.get("retrieved_chunks") or data.get("contexts") or []
        chunks: list[RetrievedChunk] = []
        for idx, item in enumerate(raw_chunks, start=1):
            if isinstance(item, dict):
                doc_id = str(item.get("doc_id") or f"EXT-{idx}")
                chunks.append(
                    RetrievedChunk(
                        doc_id=doc_id,
                        title=str(item.get("title") or doc_id),
                        url=str(item.get("url") or ""),
                        text=str(item.get("text") or item.get("content") or ""),
                        score=float(item.get("score", 1.0)),
                    )
                )

        raw_cited = data.get("cited_doc_ids")
        cited_doc_ids = (
            [str(x) for x in raw_cited]
            if isinstance(raw_cited, list)
            else extract_citations(answer)
        )

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = int(data.get("prompt_tokens", usage.get("prompt_tokens", 0)))
        completion_tokens = int(data.get("completion_tokens", usage.get("completion_tokens", 0)))
        raw_tools = data.get("tool_calls") or []
        tool_calls = [str(t) for t in raw_tools] if isinstance(raw_tools, list) else []

        return RAGAnswer(
            question=question,
            answer=answer,
            retrieved_chunks=chunks,
            cited_doc_ids=cited_doc_ids,
            latency_ms=elapsed_ms,
            model=str(data.get("model") or self.model_label),
            prompt_version=str(data.get("prompt_version") or "external"),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tool_calls=tool_calls,
        )


class DemoRAGServer:
    """Serveur HTTP multi-thread minimal exposant un RAGChatbot sur POST /chat."""

    def __init__(self, bot: RAGChatbot, host: str = "127.0.0.1", port: int = 8080) -> None:
        self.bot = bot

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                if self.path not in {"/chat", "/ask", "/"}:
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                body = json.loads(raw_body)
                question = str(body.get("question", ""))
                history = body.get("history") or None
                ans = bot.ask(question, history=history)
                out = ans.model_dump_json().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = ThreadingHTTPServer((host, port), _Handler)
        self.host, self.port = self._server.server_address
        self.url = f"http://{self.host}:{self.port}/chat"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> "DemoRAGServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
