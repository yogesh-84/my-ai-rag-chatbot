# AI RAG Chatbot

A Streamlit-based retrieval-augmented generation (RAG) prototype that enables users to ask questions about uploaded PDF or text documents through LlamaIndex and OpenAI.

## Workflow

1. Enter an OpenAI API key and upload PDF or TXT documents.
2. Process files with LlamaIndex to construct a vector index.
3. Ask a question through the chat interface.
4. The chat engine retrieves document context and generates an answer.

## Tech stack

Python · Streamlit · LlamaIndex · OpenAI

## Getting started

Requires Python, pip and an OpenAI API key with access to the model used by the application.

```bash
git clone https://github.com/yogesh-84/my-ai-rag-chatbot.git
cd my-ai-rag-chatbot
python -m venv .venv
# Activate the virtual environment for your shell.
pip install -r requirements.txt
streamlit run app.py
```

Enter the key in the application's password field and upload a small non-sensitive sample. API calls may incur costs, and model availability or dependency compatibility may require updates.

## Project structure

| File | Purpose |
| --- | --- |
| `app.py` | Document upload, indexing and chat interface |
| `requirements.txt` | Python dependencies |

## Limitations and privacy

- This is a prototype, not a production-ready multi-user service.
- Uploaded files are saved to the working directory, and the document loader can read files in that directory. Test in a dedicated local directory with non-sensitive material only.
- Retrieved document context is sent to an external model provider. Never upload confidential data or commit API keys.
- Verify generated answers against their source documents.

## Attribution

The application source credits **Sahil Shaikh**. This repository retains that attribution.
