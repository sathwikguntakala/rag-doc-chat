import json
from pathlib import Path

import pytest

from rag.chunker import chunk_pages
from rag.config import Config
from rag.evaluate import evaluate
from rag.llm import build_user_prompt
from rag.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "eval" / "sample_docs"


def make_pipe(**kw) -> RAGPipeline:
    return RAGPipeline(Config(embedder="tfidf", llm_provider="none", **kw))


def test_chunker_respects_size_and_keeps_metadata():
    page = {"text": " ".join(f"Sentence number {i} is here." for i in range(60)), "source": "a.txt", "page": 3}
    chunks = chunk_pages([page], chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(c["source"] == "a.txt" and c["page"] == 3 for c in chunks)
    assert all(len(c["text"]) <= 200 + 40 for c in chunks)  # single sentences are short here
    assert [c["id"] for c in chunks] == list(range(len(chunks)))


def test_chunker_overlap_repeats_text():
    page = {"text": " ".join(f"Sentence number {i} is here." for i in range(30)), "source": "a", "page": 1}
    chunks = chunk_pages([page], chunk_size=150, overlap=60)
    last_sentence_of_first = chunks[0]["text"].split(". ")[-1].rstrip(".") if ". " in chunks[0]["text"] else ""
    last_sentence_of_first = chunks[0]["text"].rsplit("Sentence", 1)[-1]
    assert last_sentence_of_first in chunks[1]["text"]


def test_chunker_validates_arguments():
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=100, overlap=100)


def test_retrieval_finds_right_page():
    pipe = make_pipe()
    pipe.ingest_directory(DOCS)
    top = pipe.retrieve("What does the ReLU activation function do?", k=1)[0]
    assert top["source"] == "ml_handbook.pdf" and top["page"] == 3


def test_ask_without_llm_returns_sources():
    pipe = make_pipe()
    pipe.ingest_directory(DOCS)
    ans = pipe.ask("Why package a model in a Docker container?")
    assert not ans.generated and ans.sources and "retrieval only" in ans.text


def test_ingest_upload_bytes_and_text_files():
    pipe = make_pipe()
    n = pipe.ingest_upload("notes.txt", b"Cats sleep a lot. Dogs bark at strangers. Fish swim in water.")
    assert n == 1
    assert pipe.retrieve("who barks?", k=1)[0]["source"] == "notes.txt"


def test_search_before_ingest_raises():
    pipe = make_pipe()
    with pytest.raises(RuntimeError):
        pipe.retrieve("anything")


def test_unsupported_file_type():
    pipe = make_pipe()
    with pytest.raises(ValueError):
        pipe.ingest_upload("image.png", b"...")


def test_prompt_contains_numbered_context_and_question():
    ctx = [{"source": "a.pdf", "page": 2, "text": "hello world"}]
    prompt = build_user_prompt("what?", ctx)
    assert "[1] (source: a.pdf, page 2)" in prompt and "Question: what?" in prompt


def test_eval_meets_baseline():
    """Regression guard: the offline baseline must keep working on the sample set."""
    pipe = make_pipe()
    pipe.ingest_directory(DOCS)
    questions = json.loads((ROOT / "eval" / "questions.json").read_text())
    report = evaluate(pipe, questions)
    assert report["hit@3"] >= 0.9
    assert report["mrr"] >= 0.85
