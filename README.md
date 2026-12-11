# 📄 rag-doc-chat

A **free, local-first Retrieval-Augmented Generation (RAG)** app. Upload PDFs, ask questions in plain English, and get answers **with page-level citations**. Includes a retrieval **evaluation harness**, tests, CI and Docker.

No paid APIs required: embeddings run locally, and the LLM can be a local model (Ollama) or a free-tier API (Groq / Gemini).

## How it works

```mermaid
flowchart LR
    A[PDF / TXT / MD] --> B[Loader<br/>page-aware]
    B --> C[Sentence-aware chunker<br/>with overlap]
    C --> D[Embeddings<br/>sentence-transformers]
    D --> E[(FAISS index)]
    Q[Question] --> F[Embed query]
    F --> E
    E -->|top-k chunks| G[Prompt builder<br/>numbered context]
    G --> H[LLM<br/>Ollama / Groq / Gemini]
    H --> I[Answer + citations<br/>source, page]
```

**Design choices**
- Chunks never cross page boundaries, so every answer can cite an exact `file, page`.
- The prompt forces the model to answer only from the context and to say so when the answer isn't there.
- The embedder and LLM are pluggable. If the LLM is unreachable the app degrades gracefully and still shows the retrieved sources.
- Retrieval quality is measured, not assumed (see Evaluation).

## Quick start

```bash
git clone https://github.com/sathwikguntakala/rag-doc-chat.git
cd rag-doc-chat
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then pick an LLM in the sidebar:

| Option | Cost | Setup |
|---|---|---|
| **Ollama** (local) | Free, unlimited | Install [Ollama](https://ollama.com), run `ollama pull llama3.2` |
| **Groq** | Free tier | Get a key at console.groq.com, set `GROQ_API_KEY` |
| **Gemini** | Free tier | Get a key at aistudio.google.com, set `GEMINI_API_KEY` |
| **none** | Free | Shows the retrieved passages only |

Free-tier model names and limits change over time. Override them with the `OLLAMA_MODEL`, `GROQ_MODEL` and `GEMINI_MODEL` environment variables if a default is retired.

### Command line
```python
from rag import RAGPipeline
pipe = RAGPipeline()
pipe.ingest_paths(["my_paper.pdf"])
ans = pipe.ask("What dataset did the authors use?")
print(ans.text)
for s in ans.sources:
    print(s["source"], s["page"], round(s["score"], 2))
```

## Evaluation

Retrieval is scored on `eval/questions.json`: 20 questions, each labelled with the page that contains the answer, over `eval/sample_docs/ml_handbook.pdf` (a 6-page primer, 11 chunks). A question is a **hit@k** if the right page is in the top-k chunks.

```bash
python -m rag.evaluate --embedder sbert     # semantic embeddings
python -m rag.evaluate --embedder tfidf     # offline keyword baseline
```

| Embedder | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| TF-IDF baseline | 95% | 100% | 100% | 0.967 |
| sentence-transformers (`all-MiniLM-L6-v2`) | _run it and paste your numbers_ | | | |

> **Caveat:** the sample corpus is tiny (11 chunks), so hit@3 and hit@5 are optimistic. For a meaningful number, add your own documents to `eval/sample_docs/` and write questions for them in `eval/questions.json`. The harness is the point; the benchmark is easy to extend.

The one question the baseline misses at rank 1 is a paraphrase with no shared keywords, which is where semantic embeddings should help.

## Project layout

```
app.py              Streamlit UI
rag/
  loader.py         PDF/TXT/MD -> pages
  chunker.py        sentence-aware chunking with overlap
  embeddings.py     sentence-transformers or TF-IDF
  store.py          FAISS vector store (cosine similarity)
  llm.py            Ollama / Groq / Gemini providers
  pipeline.py       ingest -> retrieve -> generate
  evaluate.py       hit@k and MRR evaluation
tests/              pytest suite (chunking, retrieval, mocked LLMs, UI smoke test)
eval/               sample PDF, labelled questions, PDF generator
.github/workflows/  CI: tests + evaluation on every push
```

## Tests and CI

```bash
pip install -r requirements-dev.txt
pytest -q
```
CI uses the offline TF-IDF embedder so it never downloads model weights.

## Deploy for free

- **Hugging Face Spaces** (Streamlit or Docker SDK): push this repo, add `GROQ_API_KEY` or `GEMINI_API_KEY` as a Space secret and pick that provider in the sidebar. Ollama isn't available on hosted free tiers.
- **Streamlit Community Cloud**: connect the GitHub repo and set the main file to `app.py`. If `sentence-transformers` is too heavy for the free tier, switch the embedder to `tfidf`.
- **Docker**: `docker build -t rag-doc-chat . && docker run -p 8501:8501 rag-doc-chat`

## Ideas to extend

- Hybrid search (BM25 + embeddings) and a cross-encoder reranker
- Streaming answers and conversation memory
- Answer-quality evaluation (faithfulness, answer relevance) on top of retrieval metrics
- Persistent vector DB (Chroma / Qdrant) for large corpora

## License
MIT
