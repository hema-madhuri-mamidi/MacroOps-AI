
from src.backend.app.rag_engine import build_sop_vector_store

if __name__ == "__main__":
    result = build_sop_vector_store()

    print("\nSOP VECTOR STORE BUILD COMPLETE")
    print("--------------------------------")
    print(f"Indexed documents: {result['indexed_documents']}")
    print(f"Collection: {result['collection_name']}")
    print(f"Embedding model: {result['embedding_model']}")