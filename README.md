# NoteSense AI

**NoteSense AI** is a small retrieval-augmented generation (RAG) study assistant. You ingest lecture PDFs, store chunked text as vector embeddings in Chroma, then ask questions: the app retrieves relevant passages and uses a local LLM (Ollama) to answer with your notes as context.

## Features

- PDF text extraction and token-aware chunking with overlap
- Persistent vector storage and semantic search (Chroma)
- Local embeddings and chat via Ollama (no paid API required for the default setup)
- Terminal chat loop with `/sources` to inspect retrieved snippets and `/quit` to exit
- Simple workflow: ingest PDFs once, then query repeatedly

## Tech stack

| Area | Technology |
|------|------------|
| Language | Python  |
| PDF parsing | PyMuPDF (`fitz`) |
| Chunking | `tiktoken` |
| Vector database | Chroma (persistent) |
| Embeddings | Ollama (e.g. `nomic-embed-text`) |
| LLM | Ollama (e.g. `llama3.2`, `phi3:mini`) |
| Config | `python-dotenv` (optional `.env`) |

## Getting started

### Prerequisites

- Python **3.10+** recommended
- [Ollama](https://ollama.com/) installed and running

Pull models (examples):

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

On slower machines, prefer a smaller chat model (e.g. `phi3:mini`) and set `OLLAMA_CHAT_MODEL` accordingly.

### Install

```bash
python -m venv .venv
```

**Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`  
**macOS / Linux:** `source .venv/bin/activate`

```bash
pip install -r requirements.txt
```

### Optional: `.env`

Create `.env` in the project root:

```env
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_EMBED_MODEL=nomic-embed-text
OLLAMA_CHAT_MODEL=llama3.2
```

### Run

Ingest PDFs (creates/updates `./chroma_db`):

```bash
python ingest.py path/to/notes.pdf
```

Chat:

```bash
python chat.py
```

**Tips:** If you change the embedding model or want a clean index, delete the `chroma_db` folder and run `ingest.py` again. Do not commit `.env` or `chroma_db/`.

## Project structure

```text
.
├── chunking.py       # Token-based chunking utilities
├── ingest.py         # PDF → chunks → embeddings → Chroma
├── chat.py           # Retrieval + Ollama chat loop
├── requirements.txt
├── .env              # optional local config (not committed)
└── chroma_db/        # vector store (generated; not committed)
```
