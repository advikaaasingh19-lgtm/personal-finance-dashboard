import os
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

BASE_DIR = Path(__file__).parent
EMBED_MODEL = "gemini-embedding-001"
DATA_DIR = BASE_DIR / "knowledge_base"
DB_DIR = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "finance_knowledge"

_client = None


def get_client():
    """Create the Gemini client on first use, not at import time."""
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY missing. Add it to .env locally "
                "or to Streamlit secrets when deployed."
            )
        _client = genai.Client(api_key=api_key)
    return _client


def embed_document(text, retries=4):
    for attempt in range(retries):
        try:
            response = get_client().models.embed_content(
                model=EMBED_MODEL,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT"
                ),
            )
            return response.embeddings[0].values
        except Exception as error:
            if attempt == retries - 1:
                raise
            print(f"Embedding attempt {attempt + 1} failed: {error}")
            time.sleep(2 ** attempt)


def chunk_text(text, max_chars=700):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    current = ""

    for paragraph in paragraphs:
        if len(current) + len(paragraph) > max_chars:
            if current:
                chunks.append(current)
            current = paragraph
        else:
            current = current + "\n\n" + paragraph if current else paragraph

    if current:
        chunks.append(current)

    return chunks


def build_index():
    """Read knowledge_base/*.txt, embed the chunks, store them in Chroma.
    Returns the new collection."""
    files = sorted(DATA_DIR.glob("*.txt"))
    if not files:
        raise RuntimeError(f"No .txt documents found in {DATA_DIR}")

    documents, metadatas, ids, embeddings = [], [], [], []

    for file in files:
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

        for index, chunk in enumerate(chunk_text(body)):
            documents.append(chunk)
            metadatas.append({
                "source": source,
                "title": title,
                "filename": file.name,
                "chunk": index,
            })
            ids.append(f"{file.stem}_{index}")
            embeddings.append(embed_document(chunk))

    if not documents:
        raise RuntimeError("Knowledge files were found but contain no text.")

    # Only touch the database once we know embedding succeeded.
    db = chromadb.PersistentClient(path=DB_DIR)
    try:
        db.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = db.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    print(f"Indexed {len(documents)} chunks into '{COLLECTION_NAME}'.")
    return collection


def main():
    build_index()


if __name__ == "__main__":
    main()