
import requests
import numpy as np


OLLAMA_URL = "http://localhost:11434/api/embeddings"
EMBEDDING_MODEL = "nomic-embed-text"


def get_embedding(text):
    """
    Generate an embedding vector for a text input using Ollama.
    """

    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    payload = {
        "model": EMBEDDING_MODEL,
        "prompt": text
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    embedding = response.json()["embedding"]

    return np.array(embedding, dtype=np.float32)


def generate_embeddings(text_chunks):
    """
    Generate embeddings for multiple text chunks.
    """

    embeddings = []

    for chunk in text_chunks:
        vector = get_embedding(chunk)
        embeddings.append(vector)

    return np.array(embeddings)
