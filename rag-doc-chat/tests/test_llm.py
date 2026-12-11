"""LLM providers tested with mocked HTTP (no network or API keys needed)."""
from unittest.mock import MagicMock, patch

import pytest
import requests

from rag.config import Config
from rag.llm import GeminiLLM, GroqLLM, LLMError, OllamaLLM, get_llm
from rag.pipeline import RAGPipeline


def fake_response(payload):
    r = MagicMock()
    r.json.return_value = payload
    r.raise_for_status.return_value = None
    return r


@patch("rag.llm.requests.post")
def test_ollama_parses_response(post):
    post.return_value = fake_response({"message": {"content": " hi there "}})
    assert OllamaLLM("http://x:1/", "m", 5).generate("sys", "user") == "hi there"
    assert post.call_args.args[0] == "http://x:1/api/chat"


@patch("rag.llm.requests.post")
def test_groq_parses_response_and_sends_key(post, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    post.return_value = fake_response({"choices": [{"message": {"content": "ok"}}]})
    assert GroqLLM("model", 5).generate("s", "u") == "ok"
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer k"


@patch("rag.llm.requests.post")
def test_gemini_parses_response(post, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    post.return_value = fake_response({"candidates": [{"content": {"parts": [{"text": "yo"}]}}]})
    assert GeminiLLM("model", 5).generate("s", "u") == "yo"


def test_missing_keys_raise_clear_errors(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError):
        GroqLLM("m", 5)
    with pytest.raises(LLMError):
        GeminiLLM("m", 5)


def test_unknown_provider():
    with pytest.raises(ValueError):
        get_llm(Config(llm_provider="nope"))


@patch("rag.llm.requests.post", side_effect=requests.exceptions.ConnectionError("refused"))
def test_pipeline_survives_unreachable_llm(_post):
    pipe = RAGPipeline(Config(embedder="tfidf", llm_provider="ollama"))
    pipe.ingest_upload("n.txt", b"Cats sleep a lot. Dogs bark loudly.")
    ans = pipe.ask("who barks?")
    assert "LLM error" in ans.text and ans.sources  # graceful: still returns sources


@patch("rag.llm.requests.post")
def test_pipeline_generates_with_llm(post):
    post.return_value = fake_response({"message": {"content": "Dogs bark [1]."}})
    pipe = RAGPipeline(Config(embedder="tfidf", llm_provider="ollama"))
    pipe.ingest_upload("n.txt", b"Cats sleep a lot. Dogs bark loudly.")
    ans = pipe.ask("who barks?")
    assert ans.generated and ans.text == "Dogs bark [1]."
    sent = post.call_args.kwargs["json"]["messages"][1]["content"]
    assert "Dogs bark loudly" in sent  # retrieved context reached the prompt
