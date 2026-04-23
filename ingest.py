"""
Usage:
  python ingest.py path/to/notes.pdf [more.pdf ...]
"""
import argparse
import os
import uuid

import fitz  # PyMuPDF
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions

from chunking import chunk_text

load_dotenv()

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "lecture_notes"


def pdf_to_text(path: str) -> str:
    doc = fitz.open(path)
    parts = []
    for page in doc:
        parts.append(page.get_text())
    doc.close()
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdfs", nargs="+", help="PDF files to ingest")
    args = parser.parse_args()

    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    embed_model = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")

    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    ollama_ef = embedding_functions.OllamaEmbeddingFunction(
        url=host,
        model_name=embed_model,
    )

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ollama_ef,
    )

    all_ids, all_docs, all_metas = [], [], []

    for pdf_path in args.pdfs:
        base = os.path.basename(pdf_path)
        print(f"Ingesting: {base}")
        raw = pdf_to_text(pdf_path)
        chunks = chunk_text(raw)
        for i, chunk in enumerate(chunks):
            cid = str(uuid.uuid4())
            all_ids.append(cid)
            all_docs.append(chunk)
            all_metas.append({"source": base, "chunk_index": i})

    if not all_docs:
        print("No text extracted. Check PDFs (scanned images need OCR).")
        return

    batch = 32
    for start in range(0, len(all_docs), batch):
        collection.add(
            ids=all_ids[start : start + batch],
            documents=all_docs[start : start + batch],
            metadatas=all_metas[start : start + batch],
        )

    print(f"Stored {len(all_docs)} chunks in {CHROMA_PATH} / collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()