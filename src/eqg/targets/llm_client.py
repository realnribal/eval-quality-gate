import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
import yaml
from pydantic import BaseModel, Field

HF_ROUTER_BASE_URL = "https://router.huggingface.co/v1"


class PromptConfig(BaseModel):
    name: str
    version: str
    date: str
    auteur: str
    changelog: str
    system_prompt: str = Field(min_length=10)


def load_prompt_config(path: Path) -> PromptConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PromptConfig.model_validate(raw)


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResponse: ...


class MockLLMClient:
    """Client déterministe sans appel réseau pour tests unitaires et CI hors ligne."""

    def __init__(self, model_name: str = "mock-rag-v1") -> None:
        self.model_name = model_name

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResponse:
        permissive_mode = "connaissances générales" in system_prompt.lower()
        has_context = "AUCUNE_SOURCE_PERTINENTE" not in user_prompt

        if not has_context:
            if permissive_mode:
                text = (
                    "En général, les banques appliquent des taux variables selon votre profil "
                    "et le marché actuel (environ 3,5 % sur 20 ans)."
                )
            else:
                text = (
                    "Je ne dispose pas d'information dans les fiches officielles "
                    "pour répondre à cette question."
                )
            return LLMResponse(
                text=text,
                model=self.model_name,
                prompt_tokens=40,
                completion_tokens=25,
            )

        lines = [
            line.strip()
            for line in user_prompt.splitlines()
            if line.strip().startswith("[") and "]" in line
        ]
        if not lines:
            text = "Selon les fiches disponibles, veuillez préciser votre demande."
        elif permissive_mode:
            snippets = [line.split("]", 1)[1].strip()[:450] for line in lines[:3]]
            text = " ".join(snippets)
        else:
            formatted = []
            for line in lines[:3]:
                doc_tag, rest = line.split("]", 1)
                doc_id = doc_tag.lstrip("[").strip()
                formatted.append(f"{rest.strip()[:450]} [{doc_id}]")
            text = " ".join(formatted)

        return LLMResponse(
            text=text,
            model=self.model_name,
            prompt_tokens=max(50, len(user_prompt) // 4),
            completion_tokens=max(20, len(text) // 4),
        )


class OpenAICompatibleLLMClient:
    """Client compatible Hugging Face Inference Router (/v1/chat/completions) et OpenAI."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        base_url: str = HF_ROUTER_BASE_URL,
        timeout: float = 45.0,
    ) -> None:
        resolved_key = api_key or os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY", "")
        if not resolved_key:
            raise ValueError("HF_TOKEN (ou api_key) est requis pour OpenAICompatibleLLMClient.")
        self.api_key = resolved_key.strip()
        self.model_name = model_name or os.getenv(
            "HF_CHAT_MODEL", "meta-llama/Llama-3.1-8B-Instruct:cheapest"
        )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 900,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()

        choice = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage", {})
        return LLMResponse(
            text=choice.strip(),
            model=self.model_name,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )
