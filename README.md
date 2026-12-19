# Technical Training Learning Assistant

An AI-powered learning assistant for technical training materials using Retrieval-Augmented Generation (RAG). The application allows learners to upload technical documents, ask questions, generate revision summaries, and create practice questions based on document content.

## 1. Project Overview

The Technical Training Learning Assistant is an EdTech application designed to make technical learning easier and more interactive.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded documents and generate answers grounded in the source material.

The system uses locally running AI models through Ollama, reducing dependence on paid external AI APIs.

## 2. Key Features

- **Document Ingestion:** Supports PDF and TXT documents.
- **Text Chunking:** Splits documents into meaningful sections for retrieval.
- **Text Embeddings:** Generates document embeddings using the `nomic-embed-text` model.
- **Semantic Search:** Retrieves relevant passages using cosine similarity.
- **AI Question Answering:** Generates answers using the `llama3.2:3b` model.
- **Source Citations:** Identifies the document chunks supporting generated answers.
- **Answer Abstention:** Avoids answering when retrieved evidence does not meet the configured similarity threshold.
- **Revision Summary:** Generates structured revision material from uploaded documents.
- **Practice Questions:** Generates topic-based practice questions with answers and source evidence.
- **Evaluation:** Tests answerability detection and retrieval performance using a 15-question evaluation dataset.
- **Interactive Interface:** Provides a Streamlit-based application.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Jupyter Notebook | Development and experimentation |
| Streamlit | Interactive user interface |
| Ollama | Local AI model execution |
| Llama 3.2 (3B) | Answer and question generation |
| Nomic Embed Text | Text embedding generation |
| NumPy | Vector operations and cosine similarity |
| Pandas | Evaluation data handling |
| PyPDF | PDF text extraction |
| Requests | Communication with Ollama API |

## 4. Project Architecture

The project follows a modular Retrieval-Augmented Generation architecture.

1. **Document Ingestion:** Reads PDF and TXT files.
2. **Text Chunking:** Divides the extracted document into meaningful sections.
3. **Embedding Generation:** Converts text chunks into numerical vectors.
4. **Semantic Retrieval:** Compares the question embedding with document embeddings using cosine similarity.
5. **Context Assembly:** Selects relevant passages for the language model.
6. **Answer Generation:** Generates an answer using the retrieved document context.
7. **Source Attribution:** Provides chunk references for supporting evidence.
8. **Learning Material Generation:** Produces revision summaries and practice questions.

## 5. Project Structure

```text
technical-training-learning-assistant/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── README.md
│   └── documents/
│       ├── concrete_training.txt
│       └── concrete_training_test.pdf
│
├── notebooks/
│   └── rag_experiments.ipynb
│
├── src/
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── retrieval.py
│   ├── generation.py
│   ├── rag_pipeline.py
│   └── learning_materials.py
│
├── tests/
│   └── evaluation_questions.csv
│
├── results/
│   ├── revision_summary.txt
│   ├── practice_questions.txt
│   ├── evaluation_results.csv
│   ├── evaluation_results_final.csv
│   ├── evaluation_metrics.csv
│   └── evaluation_metrics_final.csv
│
├── screenshots/
│
└── reports/
```

## 6. Installation and Setup

### Prerequisites

- Python 3.11
- Anaconda or Miniconda
- Ollama
- Git

### Step 1: Clone the repository

```bash
git clone https://github.com/karishakhedar05-jpg/technical-training-learning-assistant.git
cd technical-training-learning-assistant
```

### Step 2: Create and activate the environment

```bash
conda create -n rag_project python=3.11
conda activate rag_project
```

### Step 3: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Download the required Ollama models

Make sure Ollama is installed and running.

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### Step 5: Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## 7. How to Use

1. Launch the Streamlit application.
2. Upload a technical training document in PDF or TXT format.
3. Allow the application to process the document and generate embeddings.
4. Enter a question related to the uploaded material.
5. Review the generated answer and its supporting document passages.
6. Generate a revision summary for quick learning.
7. Generate practice questions to test understanding.

## 8. Evaluation

The system was evaluated using a dataset of 15 questions:

- 10 answerable questions.
- 5 unanswerable questions.

The similarity threshold was calibrated using this evaluation dataset.

### Final evaluation results

| Metric | Result |
|---|---:|
| Answerability Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| Specificity | 100% |
| Retrieval Hit Rate | 100% |

**Important:** These are results on the current 15-question evaluation dataset, using a threshold calibrated on that same dataset. They should not be interpreted as a guarantee of performance on unseen documents or questions.

## 9. Limitations and Future Improvements

- Expand the evaluation dataset with more diverse questions and documents.
- Evaluate on a separate unseen test set.
- Improve semantic duplicate detection for generated questions.
- Support additional document formats such as DOCX and HTML.
- Improve retrieval using more advanced ranking techniques.
- Add conversation history and multi-document question answering.
- Improve answer verification and factual consistency.

## 10. Author

Developed as a technical training and educational AI project using Python, Retrieval-Augmented Generation, and locally hosted language models.