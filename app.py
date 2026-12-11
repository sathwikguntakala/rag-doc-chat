"""Streamlit UI:  streamlit run app.py"""
import os
from pathlib import Path

import streamlit as st

from rag import RAGPipeline
from rag.config import Config
from rag.loader import load_bytes

st.set_page_config(page_title="Chat with your documents", page_icon="📄", layout="wide")
st.title("📄 Chat with your documents")
st.caption("Free, local-first RAG: upload PDFs, ask questions, get answers with page citations.")

# Allow API keys from Streamlit Cloud / HF Spaces secrets.
for key in ("GROQ_API_KEY", "GEMINI_API_KEY"):
    try:
        if key in st.secrets and not os.environ.get(key):
            os.environ[key] = st.secrets[key]
    except Exception:  # no secrets file configured
        pass

ss = st.session_state
ss.setdefault("docs", {})      # filename -> raw bytes
ss.setdefault("messages", [])  # chat history
ss.setdefault("pipe", None)
ss.setdefault("sig", None)

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    embedder = st.selectbox(
        "Embeddings", ["sbert", "tfidf"],
        help="sbert = semantic (downloads a small model once). tfidf = instant keyword baseline.",
    )
    provider = st.selectbox(
        "LLM", ["ollama", "groq", "gemini", "none"],
        help="ollama = local & free. groq/gemini = free-tier APIs (need a key). none = show retrieved text only.",
    )
    if provider == "groq":
        k = st.text_input("GROQ_API_KEY", type="password", value=os.environ.get("GROQ_API_KEY", ""))
        if k:
            os.environ["GROQ_API_KEY"] = k
    if provider == "gemini":
        k = st.text_input("GEMINI_API_KEY", type="password", value=os.environ.get("GEMINI_API_KEY", ""))
        if k:
            os.environ["GEMINI_API_KEY"] = k
    top_k = st.slider("Chunks to retrieve", 1, 8, 4)

    st.divider()
    uploads = st.file_uploader("Upload documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    for f in uploads or []:
        ss.docs.setdefault(f.name, f.getvalue())
    sample = Path("eval/sample_docs/ml_handbook.pdf")
    if sample.exists() and st.button("Load sample document"):
        ss.docs.setdefault(sample.name, sample.read_bytes())
    if ss.docs and st.button("Clear all documents"):
        ss.docs.clear()
        ss.messages.clear()
        ss.pipe, ss.sig = None, None
        st.rerun()
    if ss.docs:
        st.write("**Loaded:**", ", ".join(ss.docs))

# ---------------- (re)build index when documents or embedder change ----------------
signature = (embedder, tuple(sorted(ss.docs)))
if ss.docs and signature != ss.sig:
    with st.spinner("Indexing documents..."):
        try:
            pipe = RAGPipeline(Config(embedder=embedder, llm_provider=provider, top_k=top_k))
            pages = []
            for name, data in ss.docs.items():
                pages.extend(load_bytes(name, data))
            n = pipe.ingest_pages(pages)
            ss.pipe, ss.sig = pipe, signature
            st.sidebar.success(f"Indexed {n} chunks")
        except Exception as e:
            st.sidebar.error(f"Could not index documents: {e}")
            ss.pipe = None

if ss.pipe:
    ss.pipe.configure(llm_provider=provider, top_k=top_k)

# ---------------- chat ----------------
def show_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {s['source']} — page {s['page']}** (similarity {s['score']:.2f})")
            st.caption(s["text"])

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

if not ss.docs:
    st.info("Upload a document in the sidebar (or load the sample) to start.")
elif question := st.chat_input("Ask a question about your documents"):
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            ans = ss.pipe.ask(question)
        st.markdown(ans.text)
        show_sources(ans.sources)
    ss.messages.append({"role": "assistant", "content": ans.text, "sources": ans.sources})
