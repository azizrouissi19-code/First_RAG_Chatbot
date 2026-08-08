import chromadb
from sentence_transformers import SentenceTransformer

from loader import load_pdf, chunk_text

# Load the embedding model once (downloads ~80MB the first time you run this)
model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """Turn a list of text chunks into a list of embedding vectors."""
    embeddings = model.encode(chunks, show_progress_bar=True)
    return embeddings.tolist()


def get_chroma_collection(collection_name: str = "documents"):
    """Create (or load) a persistent Chroma collection stored on disk."""
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name=collection_name)
    return collection


def store_chunks(chunks: list[str], source_name: str, collection):
    """Embed the chunks and add them to the Chroma collection."""
    embeddings = embed_chunks(chunks)

    ids = [f"{source_name}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": source_name, "chunk_index": i} for i in range(len(chunks))]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )
    print(f"Stored {len(chunks)} chunks from '{source_name}' in Chroma.")


def query_chunks(question: str, collection, top_k: int = 3):
    """Embed a question and return the top_k most relevant chunks from Chroma."""
    question_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=top_k,
    )
    return results["documents"][0]  # list of top_k chunk texts


if __name__ == "__main__":
    # 1. Load and chunk the PDF
    file_path = "docs/DELORA.pdf"
    print(f"Loading {file_path}...")
    raw_text = load_pdf(file_path)
    chunks = chunk_text(raw_text)
    print(f"Split into {len(chunks)} chunks.\n")

    # 2. Set up Chroma and store the chunks (only needs to be done once per document)
    collection = get_chroma_collection()

    # Avoid re-adding the same document if you run this script multiple times
    existing_count = collection.count()
    if existing_count == 0:
        store_chunks(chunks, source_name="DELORA", collection=collection)
    else:
        print(f"Collection already has {existing_count} chunks stored, skipping re-embedding.\n")

    # 3. Test retrieval with a sample question
    test_question = "What is the Consensus-Based Bundle Algorithm?"
    print(f"\nQuery: {test_question}\n")

    top_chunks = query_chunks(test_question, collection, top_k=3)
    for i, chunk in enumerate(top_chunks, start=1):
        print(f"--- Result {i} ---")
        print(chunk[:400])  # preview first 400 chars
        print()