"""
Streamlit UI for the RAG Research Assistant.

Run from the repo root:
    streamlit run streamlit_app.py

It reuses the existing pipeline in src/ (ingest.py, chains.py, providers.py):
build a FAISS index from the sample docs or your own uploaded .txt/.md files,
then chat with the grounded, multi-turn assistant and see which sources each
answer came from.
"""
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # ingest.py caches embeddings under data/, relative to the repo root

# On Streamlit Community Cloud, keys live in st.secrets rather than .env.
try:
    for key in ("LLM_PROVIDER", "GOOGLE_API_KEY", "OPENAI_API_KEY",
                "GEMINI_CHAT_MODEL", "GEMINI_EMBEDDING_MODEL"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass  # no secrets file locally: .env is used instead

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

import ingest  # noqa: E402
from chains import RagSession  # noqa: E402

SAMPLE_DOCS = ROOT / "data" / "sample_docs"
UI_INDEX_DIR = ROOT / "data" / "faiss_index_ui"

st.set_page_config(page_title="RAG Research Assistant", page_icon="📚", layout="wide")


# ---------- helpers ----------

def provider_ready() -> tuple[str, bool]:
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    key = "GOOGLE_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    value = os.getenv(key, "")
    return provider, bool(value) and "your-" not in value


def build_index(docs_dir: Path, strategy: str, chunk_size: int, chunk_overlap: int) -> int:
    docs = ingest.load_documents(str(docs_dir))
    if strategy == "recursive":
        chunks = ingest.split_recursive(docs, chunk_size, chunk_overlap)
    elif strategy == "token":
        chunks = ingest.split_token(docs, chunk_size, chunk_overlap)
    else:
        chunks = ingest.split_semantic(docs)
    ingest.build_index(chunks, str(UI_INDEX_DIR))
    return len(docs), len(chunks)


def get_session(k: int) -> RagSession:
    """One RagSession per browser session; rebuilt when the index or k changes."""
    sig = (st.session_state.get("index_version", 0), k)
    if st.session_state.get("session_sig") != sig:
        st.session_state.rag = RagSession(str(UI_INDEX_DIR), k=k)
        st.session_state.session_sig = sig
    return st.session_state.rag


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)} retrieved chunks)"):
        for i, doc in enumerate(sources, 1):
            name = Path(doc.metadata.get("source", "unknown")).name
            snippet = doc.page_content.strip().replace("\n", " ")
            st.markdown(f"**{i}. {name}**")
            st.caption(snippet[:400] + ("…" if len(snippet) > 400 else ""))


# ---------- sidebar: setup ----------

st.sidebar.title("Setup")
provider, ready = provider_ready()
if ready:
    st.sidebar.success(f"LLM provider: {provider}")
else:
    st.sidebar.error(
        f"No API key found for '{provider}'. Add it to .env "
        "(or Streamlit secrets when deployed)."
    )

st.sidebar.subheader("1. Documents")
source = st.sidebar.radio("Use", ["Sample docs", "Upload my own"], horizontal=True)
uploads = None
if source == "Upload my own":
    uploads = st.sidebar.file_uploader(
        "Upload .txt or .md files", type=["txt", "md"], accept_multiple_files=True
    )

st.sidebar.subheader("2. Chunking")
strategy = st.sidebar.selectbox("Strategy", ["recursive", "token", "semantic"])
chunk_size = st.sidebar.slider("Chunk size", 200, 1500, 800, step=50,
                               disabled=strategy == "semantic")
chunk_overlap = st.sidebar.slider("Chunk overlap", 0, 300, 120, step=10,
                                  disabled=strategy == "semantic")

if st.sidebar.button("Build index", type="primary", disabled=not ready):
    with st.spinner("Chunking and embedding documents…"):
        try:
            if source == "Upload my own":
                if not uploads:
                    st.sidebar.warning("Upload at least one file first.")
                    st.stop()
                tmp = Path(tempfile.mkdtemp())
                for f in uploads:
                    (tmp / f.name).write_bytes(f.getvalue())
                n_docs, n_chunks = build_index(tmp, strategy, chunk_size, chunk_overlap)
            else:
                n_docs, n_chunks = build_index(SAMPLE_DOCS, strategy, chunk_size, chunk_overlap)
            st.session_state.index_version = st.session_state.get("index_version", 0) + 1
            st.session_state.messages = []
            st.session_state.index_info = f"{n_docs} documents → {n_chunks} chunks ({strategy})"
        except Exception as e:  # surface API/model errors in the UI instead of crashing
            st.sidebar.error(f"Indexing failed: {e}")

st.sidebar.subheader("3. Retrieval")
k = st.sidebar.slider("Chunks to retrieve (k)", 1, 10, 4)

if st.sidebar.button("Clear conversation"):
    st.session_state.messages = []
    if "rag" in st.session_state:
        st.session_state.rag.reset()


# ---------- main area ----------

st.title("📚 RAG Research Assistant")
st.caption(
    "LangChain + FAISS + Gemini/GPT. Answers come only from your documents, "
    "with multi-turn memory and the sources shown for every answer."
)

index_exists = (UI_INDEX_DIR / "index.faiss").exists()
if st.session_state.get("index_info"):
    st.info(f"Index ready: {st.session_state.index_info}")
elif index_exists:
    st.info("Using the existing index. Rebuild it from the sidebar to change documents or chunking.")
else:
    st.warning("Build an index from the sidebar to start chatting.")

chat_tab, eval_tab = st.tabs(["Chat", "Evaluation"])

with chat_tab:
    st.session_state.setdefault("messages", [])
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                show_sources(msg.get("sources"))

    question = st.chat_input("Ask a question about your documents",
                             disabled=not (index_exists and ready))
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and answering…"):
                try:
                    result = get_session(k).ask(question)
                    answer, sources = result["answer"], result["source_documents"]
                except Exception as e:
                    answer, sources = f"Something went wrong: {e}", []
            st.markdown(answer)
            show_sources(sources)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

with eval_tab:
    st.subheader("How answers are checked")
    st.markdown(
        "`eval/evaluate.py` runs a labeled test set through the same chain and reports:\n"
        "- **Answer relevance**: cosine similarity between the answer and a reference answer\n"
        "- **Retrieval precision@k**: whether the correct source document is in the top-k chunks\n"
        "- **Hallucination rate**: an LLM grader splits each answer into claims and checks "
        "each one against the retrieved context"
    )
    st.markdown("**Last measured results** (4-question test set, 2-document sample corpus):")
    st.table({
        "Metric": ["Answer relevance (mean cosine)", "Retrieval precision@4",
                   "Hallucination rate"],
        "Score": ["0.840", "1.000", "0.000"],
    })
    st.caption(
        "Small test set: treat these as 'the pipeline works correctly on a known set', "
        "not as performance at scale. Rerun with "
        "`python eval/evaluate.py --index_dir data/faiss_index --test_set eval/test_set.jsonl --k 4`."
    )
