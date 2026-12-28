# Document RAG

A local-first retrieval-augmented generation prototype using Streamlit, OpenAI embeddings and chat, and a persistent SQLite vector store. Upload selected PDF/TXT files, organize collections, retrieve relevant passages and inspect cited sources.

## Highlights

- In-memory extraction with page metadata, chunking and upload limits
- Separate workspace databases and session-local API clients
- Persistent named collections with embedding-model consistency
- Source excerpts, page references and similarity scores
- Conversation reset, validation and error handling
- Offline retrieval smoke evaluation and automated unit tests

## Architecture

```text
PDF / TXT -> extract + chunk -> embed -> workspace SQLite database
Question -> embed -> cosine retrieval -> source-grounded prompt -> answer + sources
```

## Run locally

```bash
git clone https://github.com/yogesh-84/my-ai-rag-chatbot.git
cd my-ai-rag-chatbot
python -m venv .venv
# Activate the environment for your shell.
pip install -r requirements.txt
streamlit run app.py
```

Enter your own OpenAI API key in the sidebar. Create a collection, index non-sensitive documents, then ask a question. The default models are configurable; access and cost depend on your provider account. Save the private workspace key to reopen existing local collections.

Optional environment variables (set in your shell): RAG_DATA_DIR, EMBEDDING_MODEL, CHAT_MODEL.

### Docker (local only)

```bash
docker build -t document-rag .
docker volume create rag-data
docker run --rm -p 127.0.0.1:8501:8501 -v rag-data:/app/data document-rag
```

Use the app at http://localhost:8501.

## Tests and evaluation

```bash
python -m unittest discover -s tests -v
python evaluate.py
```

The evaluation validates deterministic ranking using synthetic vectors. It is not a benchmark of real-world retrieval or language-model accuracy. Add representative question/answer pairs and judge retrieval recall and answer grounding before deployment.

## Privacy, limits and attribution

This is a local prototype, **not a public multi-user service**. Workspace keys isolate storage but are not authentication. Extracted text and embeddings persist locally in data/; protect that directory and delete the relevant workspace database when no longer needed. Do not upload sensitive or unauthorized documents. Text passages are sent to an external model provider, and model responses may be inaccurate or contain incomplete citations. Scanned PDFs require OCR. No raw uploads or API keys are intentionally written to disk.

**Maintainer: Yogesh Kamble** ([@yogesh-84](https://github.com/yogesh-84)).

The previous application source credits **Sahil Shaikh**; original source attribution is retained. Verify reuse permissions before distributing modified code.
