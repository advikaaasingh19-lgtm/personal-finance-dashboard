import os
import chromadb

from dotenv import load_dotenv
from google.genai import types

from build_knowledge import (
    build_index, get_client, DB_DIR, COLLECTION_NAME, EMBED_MODEL
)

load_dotenv()


def get_collection():
    db = chromadb.PersistentClient(path=DB_DIR)
    try:
        return db.get_collection(name=COLLECTION_NAME)
    except Exception:
        return build_index()  # first run on a fresh server


def embed_query(text):
    response = get_client().models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return response.embeddings[0].values


def retrieve_context(question, top_k=3):
    collection = get_collection()

    results = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved.append(
            f"Source title: {metadata['title']}\n"
            f"Source URL: {metadata['source']}\n"
            f"Similarity distance: {distance:.4f}\n"
            f"Retrieved passage:\n{document}"
        )

    return "\n\n".join(retrieved)