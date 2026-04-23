"""
Usage:
  python chat.py
"""
import os

import requests
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions

load_dotenv()

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "lecture_notes"


def build_context(docs: list[str], max_chars: int = 6000) -> str:
    parts, total = [], 0
    for d in docs:
        if total + len(d) > max_chars:
            break
        parts.append(d)
        total += len(d)
    return "\n\n---\n\n".join(parts)


def ollama_chat(host: str, model: str, system: str, user: str) -> str:
    r = requests.post(
        f"{host.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        },
        timeout=300,
    )
    r.raise_for_status()
    data = r.json()
    return data["message"]["content"]


def main():
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    embed_model = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    chat_model = os.environ.get("OLLAMA_CHAT_MODEL", "llama3.2")

    chroma = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = embedding_functions.OllamaEmbeddingFunction(
        url=host,
        model_name=embed_model,
    )
    collection = chroma.get_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )

    print("Lecture RAG chat (Ollama). Commands: /quit, /sources")
    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        if q == "/quit":
            break

        n_results = 5
        res = collection.query(query_texts=[q], n_results=n_results)
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]

        if q == "/sources":
            for i, (doc, meta) in enumerate(zip(docs, metas), 1):
                src = meta.get("source", "?") if meta else "?"
                preview = (doc or "")[:200].replace("\n", " ")
                print(f"  {i}. {src}: {preview}...")
            continue

        context = build_context([d for d in docs if d])

        system = """You are a study assistant. Answer using ONLY the context below.
If the context is insufficient, say what is missing and suggest what to look up in the notes.
Be concise; use bullet points when helpful."""

        user_msg = f"""Context from lecture notes:
{context}

Question: {q}"""

        try:
            answer = ollama_chat(host, chat_model, system, user_msg)
        except requests.HTTPError as e:
            print(f"\nOllama error: {e}\nIs Ollama running? Did you `ollama pull {chat_model}`?")
            continue

        print(f"\nAssistant:\n{answer}")

        if metas:
            srcs = sorted({m.get("source", "?") for m in metas if m})
            if srcs:
                print(f"\n(Sources: {', '.join(srcs)})")


if __name__ == "__main__":
    main()