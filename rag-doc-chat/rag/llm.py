"""LLM providers. All have a free option: Ollama (local), Groq (free tier), Gemini (free tier)."""
import os

import requests

SYSTEM_PROMPT = (
    "You answer questions using ONLY the context excerpts provided. "
    "Cite the supporting excerpts inline like [1] or [2][3]. "
    "If the context does not contain the answer, reply exactly: "
    "\"I couldn't find that in the provided documents.\" Do not use outside knowledge."
)


class LLMError(RuntimeError):
    pass


def _post(url: str, timeout: int, **kwargs) -> dict:
    try:
        resp = requests.post(url, timeout=timeout, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError as e:
        raise LLMError(f"Could not reach {url}. Is the service running? ({e})") from e
    except requests.exceptions.HTTPError as e:
        raise LLMError(f"LLM request failed: {e.response.status_code} {e.response.text[:300]}") from e
    except requests.exceptions.RequestException as e:
        raise LLMError(f"LLM request failed: {e}") from e


def build_user_prompt(question: str, contexts: list[dict]) -> str:
    blocks = [
        f"[{i}] (source: {c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(contexts, start=1)
    ]
    return "Context:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


class OllamaLLM:
    def __init__(self, url: str, model: str, timeout: int):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout

    def generate(self, system: str, user: str) -> str:
        data = _post(
            f"{self.url}/api/chat",
            self.timeout,
            json={
                "model": self.model,
                "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": 0.1},
            },
        )
        return data["message"]["content"].strip()


class GroqLLM:
    def __init__(self, model: str, timeout: int):
        self.model, self.timeout = model, timeout
        self.key = os.environ.get("GROQ_API_KEY")
        if not self.key:
            raise LLMError("Set GROQ_API_KEY (free key from console.groq.com).")

    def generate(self, system: str, user: str) -> str:
        data = _post(
            "https://api.groq.com/openai/v1/chat/completions",
            self.timeout,
            headers={"Authorization": f"Bearer {self.key}"},
            json={
                "model": self.model,
                "temperature": 0.1,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
        )
        return data["choices"][0]["message"]["content"].strip()


class GeminiLLM:
    def __init__(self, model: str, timeout: int):
        self.model, self.timeout = model, timeout
        self.key = os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise LLMError("Set GEMINI_API_KEY (free key from aistudio.google.com).")

    def generate(self, system: str, user: str) -> str:
        data = _post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            self.timeout,
            headers={"x-goog-api-key": self.key},
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0.1},
            },
        )
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError) as e:
            raise LLMError(f"Unexpected Gemini response: {str(data)[:300]}") from e


def get_llm(cfg):
    p = cfg.llm_provider
    if p == "none":
        return None
    if p == "ollama":
        return OllamaLLM(cfg.ollama_url, cfg.ollama_model, cfg.request_timeout)
    if p == "groq":
        return GroqLLM(cfg.groq_model, cfg.request_timeout)
    if p == "gemini":
        return GeminiLLM(cfg.gemini_model, cfg.request_timeout)
    raise ValueError(f"Unknown LLM provider '{p}' (use ollama, groq, gemini or none)")
