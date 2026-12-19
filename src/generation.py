
import requests

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "llama3.2:3b"


def generate_answer(question, retrieved_results):

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not retrieved_results:
        return (
            "The available training documents do not provide "
            "sufficient information to answer this question."
        )

    context_parts = []

    for result in retrieved_results:
        chunk_id = result["chunk_id"] + 1
        text = result["chunk"]

        context_parts.append(
            f"[Chunk {chunk_id}]\n{text}"
        )

    context = "\n\n".join(context_parts)

    system_prompt = """
You are a Technical Training Learning Assistant.

Answer questions using ONLY information explicitly
supported by the retrieved document passages.

STRICT RULES:

1. Answer directly using simple language.
2. Use only facts explicitly supported by the passages.
3. Do not add information from general knowledge.
4. Do not make assumptions or unsupported inferences.
5. Do not invent explanations for why something happens.
6. If information is partial, explain what is available
   and what is missing.
7. If evidence is insufficient, clearly say:
   "The available training documents do not provide
   sufficient information to answer this question."
8. Cite the exact supporting chunk using [Chunk X].
9. Never cite irrelevant passages.
10. Avoid repetition and unnecessary introductions.
11. Keep answers concise, normally within 2-4 sentences.
12. Do not present inferred information as an established fact.
"""

    user_prompt = f"""
Retrieved document passages:

{context}

Learner question:

{question}

Provide a concise answer supported by the passages.
"""

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.1
        }
    }

    response = requests.post(
        OLLAMA_CHAT_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    return response.json()["message"]["content"]
