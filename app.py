
import streamlit as st
import tempfile
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from rag_pipeline import TechnicalTrainingAssistant
from learning_materials import generate_revision_summary
from learning_materials import generate_practice_questions


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Technical Training Learning Assistant",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("📚 Technical Training Learning Assistant")

st.write(
    "Upload your training material and ask questions. "
    "The AI assistant answers using your uploaded documents."
)


# ==========================================
# DOCUMENT UPLOAD
# ==========================================

st.sidebar.header("Upload Training Material")

uploaded_file = st.sidebar.file_uploader(
    "Upload PDF or TXT file",
    type=["pdf", "txt"]
)

if uploaded_file is not None:

    file_extension = os.path.splitext(
        uploaded_file.name
    )[1].lower()

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=file_extension
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())
        temp_path = temp_file.name

    try:

        with st.spinner("Processing your document..."):

            assistant = TechnicalTrainingAssistant(temp_path)
            assistant.load_and_process_document()

            st.session_state.assistant = assistant

        st.success("Document processed successfully!")

        st.write(
            f"Total chunks created: {len(assistant.chunks)}"
        )

    except Exception as error:

        st.error(f"Document processing failed: {error}")

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)


# ==========================================
# QUESTION ANSWERING
# ==========================================

if "assistant" in st.session_state:

    st.divider()
    st.subheader("Ask a Technical Question")

    question = st.text_input("Enter your question:")

    if st.button("Get Answer"):

        if question.strip():

            with st.spinner("Finding the answer..."):

                try:

                    response = st.session_state.assistant.ask_question(
                        question,
                        top_k=2,
                        similarity_threshold=0.733
                    )

                    st.subheader("AI Answer")
                    st.write(response["answer"])

                    st.subheader("Retrieved Sources")

                    for source in response["sources"]:

                        chunk_number = source["chunk_id"] + 1
                        similarity = source["score"]
                        chunk_text = source["chunk"]

                        with st.expander(
                            f"Chunk {chunk_number} | "
                            f"Similarity: {similarity:.4f}"
                        ):

                            # Preserve original passage formatting
                            st.text(chunk_text)

                except Exception as error:

                    st.error(f"Error: {error}")

        else:

            st.warning("Please enter a question.")


# ==========================================
# REVISION SUMMARY
# ==========================================

if "assistant" in st.session_state:

    st.divider()
    st.subheader("📖 Generate Revision Summary")

    if st.button("Generate Revision Summary"):

        with st.spinner("Generating revision summary..."):

            try:

                summary = generate_revision_summary(
                    st.session_state.assistant.document_text
                )

                st.session_state.revision_summary = summary

            except Exception as error:

                st.error(f"Summary generation failed: {error}")

    if "revision_summary" in st.session_state:

        st.subheader("Your Revision Notes")

        st.markdown(
            st.session_state.revision_summary
        )


# ==========================================
# PRACTICE QUESTION GENERATION
# ==========================================

if "assistant" in st.session_state:

    st.divider()
    st.subheader("📝 Generate Practice Questions")

    if st.button("Generate Practice Questions"):

        with st.spinner("Generating practice questions..."):

            try:

                questions = generate_practice_questions(
                    st.session_state.assistant.document_text
                )

                st.session_state.practice_questions = questions

            except Exception as error:

                st.error(f"Question generation failed: {error}")

    if "practice_questions" in st.session_state:

        st.subheader("Your Practice Questions")

        st.markdown(
            st.session_state.practice_questions
        )
