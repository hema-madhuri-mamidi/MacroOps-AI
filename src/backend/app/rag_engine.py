
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError
from sentence_transformers import SentenceTransformer

from src.backend.app.data_loader import load_all_datasets


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

load_dotenv(PROJECT_ROOT / ".env")

_DEFAULT_DB_DIRECTORY = PROJECT_ROOT / "data" / "operational" / "chroma_db"
_CONFIGURED_DB_DIRECTORY = os.getenv("SOP_CHROMA_DIR", "").strip()
DB_DIRECTORY = (
    Path(_CONFIGURED_DB_DIRECTORY).expanduser()
    if _CONFIGURED_DB_DIRECTORY
    else _DEFAULT_DB_DIRECTORY
)

COLLECTION_NAME = "macroops_approved_sops"

LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


# --------------------------------------------------
# 2. LOAD LOCAL EMBEDDING MODEL
# --------------------------------------------------

_embedding_model = None


def get_embedding_model():
    global _embedding_model

    if _embedding_model is None:
        print("Loading local embedding model...")

        _embedding_model = SentenceTransformer(
            LOCAL_EMBEDDING_MODEL
        )

    return _embedding_model


# --------------------------------------------------
# 3. CONNECT TO CHROMADB
# --------------------------------------------------

def get_collection():

    DB_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(DB_DIRECTORY)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    return collection


# --------------------------------------------------
# 4. CONNECT TO GEMINI
# --------------------------------------------------

def get_gemini_client(timeout_ms: int = 90000):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing from .env"
        )

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms
        ),
    )


# --------------------------------------------------
# 5. BUILD SOP VECTOR DATABASE
# --------------------------------------------------

def build_sop_vector_store():

    print("Loading SOP dataset...")

    datasets = load_all_datasets()

    sop_data = datasets["sop_knowledge"].copy()

    # Only approved SOP sections are indexed.
    sop_data = sop_data[
        sop_data["approval_status"]
        .astype(str)
        .str.casefold()
        == "approved"
    ]

    if sop_data.empty:
        raise ValueError(
            "No approved SOP documents found"
        )

    documents = []
    ids = []
    metadatas = []

    # Prepare individual SOP sections.
    for index, (_, row) in enumerate(
        sop_data.iterrows()
    ):

        document_id = str(row["document_id"])

        # Every section receives a unique ID.
        chunk_id = (
            f"{document_id}_SECTION_{index:03d}"
        )

        document = (
            f"Title: {row['title']}\n"
            f"Section: {row['section']}\n"
            f"Content: {row['text']}"
        )

        documents.append(document)

        ids.append(chunk_id)

        metadatas.append({
            "title": str(row["title"]),
            "section": str(row["section"]),
            "exception_category": str(
                row["exception_category"]
            ),
            "version": str(row["version"]),
            "owner": str(row["owner"]),
            "document_id": document_id,
        })

    print(
        f"Prepared {len(documents)} approved SOP sections."
    )

    # Generate embeddings before modifying existing index.
    model = get_embedding_model()

    embeddings = model.encode(
        documents,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).tolist()

    # Connect to ChromaDB.
    collection = get_collection()

    # Remove old records only after embeddings succeed.
    existing = collection.get()

    if existing["ids"]:
        collection.delete(
            ids=existing["ids"]
        )

    # Store the new SOP sections.
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return {
        "indexed_documents": collection.count(),
        "collection_name": COLLECTION_NAME,
        "embedding_model": LOCAL_EMBEDDING_MODEL,
    }


# --------------------------------------------------
# 6. SEMANTIC SOP SEARCH
# --------------------------------------------------

def search_sop_semantic(
    query: str,
    top_k: int = 5
):

    _validate_sop_query(query, top_k)

    collection = get_collection()

    if collection.count() == 0:
        raise ValueError(
            "SOP vector store is empty. Build it first."
        )

    return _query_sop_collection(collection, query, top_k)


def search_sop_semantic_readonly(
    query: str,
    top_k: int = 5,
):
    """Fail closed because the installed persistent client is not read-only."""
    _validate_sop_query(query, top_k)
    database_file = DB_DIRECTORY / "chroma.sqlite3"
    if not DB_DIRECTORY.is_dir() or not database_file.is_file():
        return []
    if database_file.stat().st_size == 0:
        return []

    raise RuntimeError(
        "Safe read-only retrieval is unavailable with the installed "
        "Chroma persistent client; refusing to initialize it."
    )


def _validate_sop_query(query: str, top_k: int) -> None:
    if not query or not query.strip():
        raise ValueError(
            "Search query cannot be empty"
        )

    if top_k < 1 or top_k > 20:
        raise ValueError(
            "top_k must be between 1 and 20"
        )


def _query_sop_collection(collection, query: str, top_k: int):
    model = get_embedding_model()

    # Convert user question into an embedding.
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
    ).tolist()

    # Retrieve the most similar SOP sections.
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(
            top_k,
            collection.count()
        ),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    matches = []

    for index, document in enumerate(
        results["documents"][0]
    ):

        matches.append({
            "content": document,
            "metadata": results["metadatas"][0][index],
            "distance": results["distances"][0][index],
        })

    return matches


# --------------------------------------------------
# 7. GEMINI-POWERED RAG ANSWER GENERATION
# --------------------------------------------------

def answer_sop_question(
    query: str,
    top_k: int = 5
):

    # STEP 1: Retrieve approved SOP sections.
    matches = search_sop_semantic(
        query,
        top_k
    )

    print("\nSOP retrieval successful.")

    print(
        f"Retrieved {len(matches)} SOP sections."
    )

    if not matches:
        return {
            "answer": (
                "I could not find relevant approved "
                "SOP information for this question."
            ),
            "sources": [],
        }

    # STEP 2: Check retrieval relevance.
    if matches[0]["distance"] > 0.65:

        return {
            "answer": (
                "I could not find sufficiently relevant "
                "approved SOP information to answer "
                "this question."
            ),
            "sources": [],
        }

    # STEP 3: Prepare retrieved SOP context.
    context = "\n\n".join(
        f"Source {index + 1}:\n{match['content']}"
        for index, match in enumerate(matches)
    )

    # STEP 4: Prepare grounded prompt.
    prompt = f"""
You are MacroOps AI, an operations SOP assistant.

Answer the user's question using ONLY the
approved SOP context provided below.

IMPORTANT RULES:

1. Do not invent policies, procedures, timings,
   or approval requirements.

2. If the context does not contain the answer,
   clearly say that the SOP information is insufficient.

3. Give clear, practical, step-by-step answers
   when appropriate.

4. Never claim that an action has been performed.

5. Cite relevant sources using their source numbers,
   for example [Source 1].

6. Distinguish documented SOP requirements from
   suggestions. Do not present suggestions as policy.

APPROVED SOP CONTEXT:

{context}

USER QUESTION:

{query}
"""

    # STEP 5: Generate response using Gemini.
    client = get_gemini_client()

    try:

        print("Sending context to Gemini...")

        response = client.models.generate_content(
            model=os.getenv(
                "GEMINI_MODEL",
                DEFAULT_GEMINI_MODEL
            ),
            contents=prompt,
        )

        print("Gemini response received!")

        answer = response.text or (
            "Gemini did not return a text response."
        )

    except ServerError as error:

        print(
            f"Gemini server temporarily unavailable: {error}"
        )

        answer = (
            "The relevant SOP sections were retrieved "
            "successfully, but Gemini is temporarily "
            "unavailable. Please try again shortly."
        )

    finally:
        client.close()

    # STEP 6: Prepare source references.
    sources = []

    for match in matches:

        metadata = match["metadata"]

        sources.append({
            "document_id": metadata["document_id"],
            "title": metadata["title"],
            "section": metadata["section"],
            "distance": match["distance"],
        })

    # STEP 7: Return final result.
    return {
        "answer": answer,
        "sources": sources,
    }
