print("Build knowledge script started!")
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

EMBED_MODEL = "gemini-embedding-001"
DATA_DIR = Path("knowledge_base")
DB_DIR = "./chroma_db"
COLLECTION_NAME = "finance_knowledge"


def embed_document(text):
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT"
        )
    )

    return response.embeddings[0].values


def chunk_text(text, max_chars=700):
    paragraphs = [
        p.strip() for p in text.split("\n\n")
        if p.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:
        if len(current) + len(paragraph) > max_chars:
            if current:
                chunks.append(current)
            current = paragraph
        else:
            current = (
                current + "\n\n" + paragraph
                if current else paragraph
            )

    if current:
        chunks.append(current)

    return chunks


def main():
    db = chromadb.PersistentClient(path=DB_DIR)

    # Rebuild the collection on each ingestion run.
    try:
        db.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = db.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    metadatas = []
    ids = []
    embeddings = []

    for file in DATA_DIR.glob("*.txt"):
        raw = file.read_text(encoding="utf-8")

        source = "Unknown source"
        title = file.stem

        for line in raw.splitlines():
            if line.startswith("SOURCE:"):
                source = line.replace("SOURCE:", "").strip()
            elif line.startswith("TITLE:"):
                title = line.replace("TITLE:", "").strip()

        body = "\n".join(
            line for line in raw.splitlines()
            if not line.startswith("SOURCE:")
            and not line.startswith("TITLE:")
        ).strip()

        chunks = chunk_text(body)

        for index, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({
                "source": source,
                "title": title,
                "filename": file.name,
                "chunk": index
            })
            ids.append(f"{file.stem}_{index}")
            embeddings.append(embed_document(chunk))

    if not documents:
        raise RuntimeError(
            "No .txt documents found in knowledge_base/"
        )

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print(f"Indexed {len(documents)} chunks successfully.")
    print(f"Collection: {COLLECTION_NAME}")


if __name__ == "__main__":
    main()
