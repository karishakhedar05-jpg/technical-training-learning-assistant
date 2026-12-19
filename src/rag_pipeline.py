
from ingestion import load_document
from chunking import chunk_text
from embeddings import generate_embeddings
from retrieval import cosine_similarity_search
from generation import generate_answer


class TechnicalTrainingAssistant:

    def __init__(self, document_path):
        self.document_path = document_path
        self.document_text = None
        self.chunks = []
        self.embeddings = None

    def load_and_process_document(self):

        print("Loading document...")

        self.document_text = load_document(
            self.document_path
        )

        if isinstance(self.document_text, list):
            self.document_text = "\n".join(
                page["text"] for page in self.document_text
            )

        print("Splitting document into chunks...")

        self.chunks = chunk_text(self.document_text)

        print("Generating embeddings...")

        self.embeddings = generate_embeddings(
            self.chunks
        )

        print("Document processing completed!")
        print("Total chunks:", len(self.chunks))
        print("Embedding shape:", self.embeddings.shape)

    def ask_question(
        self,
        question,
        top_k=2,
        similarity_threshold=0.733
    ):

        if self.embeddings is None:
            raise ValueError(
                "Please process a document before asking questions."
            )

        print("\nRetrieving relevant passages...")

        results = cosine_similarity_search(
            question,
            self.chunks,
            self.embeddings,
            top_k=top_k
        )

        if similarity_threshold is not None:
            if results[0]["score"] < similarity_threshold:
                return {
                    "question": question,
                    "answer": (
                        "The available training documents do not "
                        "provide sufficient information to answer "
                        "this question."
                    ),
                    "sources": results
                }

        answer = generate_answer(question, results)

        return {
            "question": question,
            "answer": answer,
            "sources": results
        }
