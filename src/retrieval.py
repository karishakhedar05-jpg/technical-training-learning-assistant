
import numpy as np
from embeddings import get_embedding


def cosine_similarity_search(
    query,
    document_chunks,
    document_embeddings,
    top_k=3
):
    """
    Retrieve the most relevant document chunks
    using cosine similarity.
    """

    if not document_chunks:
        raise ValueError("No document chunks available.")

    if len(document_chunks) != len(document_embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    # Generate embedding for learner's question
    query_embedding = get_embedding(query)

    # Normalize query vector
    query_norm = np.linalg.norm(query_embedding)

    if query_norm == 0:
        raise ValueError("Query embedding has zero norm.")

    query_embedding = query_embedding / query_norm

    # Normalize document vectors
    document_norms = np.linalg.norm(
        document_embeddings,
        axis=1,
        keepdims=True
    )

    normalized_documents = (
        document_embeddings /
        np.maximum(document_norms, 1e-12)
    )

    # Calculate cosine similarity
    similarities = np.dot(
        normalized_documents,
        query_embedding
    )

    # Get top relevant chunks
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "chunk": document_chunks[index],
            "score": float(similarities[index]),
            "chunk_id": int(index)
        })

    return results
