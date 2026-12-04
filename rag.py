import os
import chromadb

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
DB_DIR = "./chroma_db"
COLLECTION_NAME = "finance_knowledge"

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY missing. Check your .env file.")

client = genai.Client(api_key=api_key)

db = chromadb.PersistentClient(path=DB_DIR)


def embed_query(text):
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    return response.embeddings[0].values


def retrieve_context(question, top_k=3):

    collection = db.get_collection(name=COLLECTION_NAME)

    count = collection.count()

    if count == 0:
        return "No financial knowledge documents are indexed yet."

    query_embedding = embed_query(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for index, (document, metadata, distance) in enumerate(
        zip(documents, metadatas, distances),
        start=1
    ):

        title = metadata.get("title", "Untitled document")
        source = metadata.get("source", "Source URL unavailable")

        retrieved.append(
            f"""
[Source {index}]
Title: {title}
URL: {source}
Retrieved passage:
{document}
"""
        )

    return "\n\n".join(retrieved)


if __name__ == "__main__":

    question = "How can I create a monthly budget?"

    results = retrieve_context(question)

    print("\nRetrieved Context:\n")
    print(results)
