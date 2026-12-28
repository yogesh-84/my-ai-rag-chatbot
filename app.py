"""Streamlit workspace for retrieval-augmented document Q&A."""
import os
import streamlit as st
from src.ingestion import extract_chunks, MAX_BATCH_BYTES
from src.embeddings import OpenAIEmbedder
from src.retrieval import VectorStore, workspace_path, new_workspace, collection_name
from src.chatbot import answer_question, source_label

st.set_page_config(page_title="Document RAG", page_icon="📚", layout="wide")
st.title("Document RAG")
st.caption("Ask questions about selected documents and review the supporting passages.")
st.session_state.setdefault("workspace", new_workspace())
st.session_state.setdefault("history", [])
st.session_state.setdefault("context", None)

with st.sidebar:
    st.header("Workspace")
    st.caption("Keep this key private to reopen your local collection. It is not multi-user authentication.")
    st.code(st.session_state.workspace)
    existing = st.text_input("Reopen workspace", type="password", placeholder="32-character workspace key")
    if st.button("Open workspace", disabled=not existing):
        try:
            workspace_path(os.getenv("RAG_DATA_DIR", "data"), existing.strip())
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state.workspace = existing.strip()
            st.session_state.history = []
            st.rerun()
    if st.button("Start new workspace"):
        st.session_state.workspace = new_workspace()
        st.session_state.history = []
        st.rerun()
    api_key = st.text_input("OpenAI API key", type="password")
    embedding_model = st.text_input("Embedding model", value=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    chat_model = st.text_input("Chat model", value=os.getenv("CHAT_MODEL", "gpt-4o-mini"))
    st.caption("API usage may incur charges. Only use documents you are authorized to send to the provider.")

store = VectorStore(workspace_path(os.getenv("RAG_DATA_DIR", "data"), st.session_state.workspace))
collections = store.collections()
new_or_selected = st.selectbox("Collection", collections + ["Create a collection"], index=len(collections) if not collections else 0)
name = st.text_input("New collection name", "My documents") if new_or_selected == "Create a collection" else new_or_selected
try:
    collection = collection_name(name)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
models = store.models(collection)
if models and embedding_model != models[0]:
    st.warning(f"This collection uses {models[0]}. Match that model or create a new collection.")
    st.stop()

context = (st.session_state.workspace, collection, embedding_model, chat_model)
if st.session_state.context != context:
    st.session_state.history = []
    st.session_state.context = context

with st.expander("Add PDF or TXT documents", expanded=not models):
    uploads = st.file_uploader("Choose files (10 MB each, 25 MB total)", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Index documents", type="primary", disabled=not api_key.strip() or not uploads):
        try:
            if sum(f.size for f in uploads) > MAX_BATCH_BYTES:
                raise ValueError("Combined upload exceeds 25 MB.")
            if len(uploads) > 10:
                raise ValueError("Upload no more than ten files at once.")
            chunks = []
            for uploaded in uploads:
                chunks.extend(extract_chunks(uploaded.name, uploaded.getvalue()))
            chunks = list({c.id: c for c in chunks}.values())
            if len(chunks) > 1500:
                raise ValueError("Index at most 1,500 chunks per batch.")
            with st.spinner("Embedding selected passages…"):
                embedder = OpenAIEmbedder(api_key, embedding_model)
                vectors = embedder.embed([c.text for c in chunks])
                store.add(collection, embedding_model, chunks, vectors)
            st.session_state.history = []
            st.success(f"Indexed {len(chunks)} passages.")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
        except Exception:
            st.error("Indexing failed. Check the API key, model access, document format and connection.")

if st.button("Clear conversation"):
    st.session_state.history = []
    st.rerun()
st.subheader("Ask your documents")
for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        for source in message.get("sources", []):
            with st.expander(source["label"]):
                st.write(source["text"])
                st.caption(f"Similarity: {source['score']:.3f}")

question = st.chat_input("Ask a question", disabled=not api_key.strip() or not models, max_chars=2000)
if question and question.strip():
    try:
        with st.spinner("Retrieving passages…"):
            embedder = OpenAIEmbedder(api_key, embedding_model)
            hits = store.search(collection, embedding_model, embedder.embed([question])[0])
            answer, cited = answer_question(embedder.client, chat_model, question, hits, st.session_state.history)
        sources = [{"label": f"[{i}] {source_label(h)}" + ("" if i in cited else " (retrieved)"),
                    "text": h.chunk.text, "score": h.score} for i, h in enumerate(hits, 1)]
        st.session_state.history.extend([{"role": "user", "content": question},
                                         {"role": "assistant", "content": answer, "sources": sources}])
        st.session_state.history = st.session_state.history[-30:]
        st.rerun()
    except Exception:
        st.error("Unable to answer. Check API credentials, model availability and your connection.")
if not models:
    st.info("Index a document collection to begin.")
st.caption("Prototype originally credited to Sahil Shaikh. This refactor adds isolated workspace retrieval.")
