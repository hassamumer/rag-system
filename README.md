## Project Overview

This repository implements a complete **Retrieval-Augmented Generation (RAG)** system in Python.
Users can upload documents, which are then chunked, embedded, stored in a **ChromaDB** vector
database, and queried via a **Streamlit** user interface. An **OpenAI** LLM answers questions
grounded in retrieved context and returns citations (filename, page number, chunk id).

Key features:

- **Document ingestion** for PDF and TXT files
- **Token-based chunking** (800 tokens, 120 overlap)
- **Embeddings** with `sentence-transformers/all-MiniLM-L6-v2`
- **Vector storage and retrieval** using ChromaDB
- **Hybrid retrieval** combining dense vectors and keyword overlap
- **Conversation memory** (last 3 Q/A turns)
- **Grounded answering** with explicit citations
- **Evaluation script** with example questions

---

## Architecture Diagram (text)

High-level architecture:

- **User / UI**
  - `ui/streamlit_app.py`
    - Uploads documents
    - Sends questions
    - Displays answers and sources

- **RAG Pipeline**
  - `app/ingestion.py`
    - Reads PDF/TXT
    - Extracts text per page
    - Calls chunker
  - `app/chunking.py`
    - Token-based chunking (800 size, 120 overlap)
    - Builds metadata (filename, page_number, chunk_id)
  - `app/embeddings.py`
    - Uses `sentence-transformers/all-MiniLM-L6-v2`
    - Generates embeddings for chunks and queries
  - `app/vector_store.py`
    - Wraps ChromaDB (persistent client)
    - `add_documents()` to index chunks
    - `query_documents()` to retrieve by embedding
  - `app/retriever.py`
    - Computes query embedding
    - Retrieves top-k results from Chroma
    - Optionally combines vector similarity with keyword overlap (hybrid retrieval)
  - `app/rag_pipeline.py`
    - Orchestrates retrieval + OpenAI call
    - Builds prompts enforcing “answer only from context”
    - Formats answers and citations

- **Evaluation**
  - `evaluation/test_questions.py`
    - Runs a set of example questions through the pipeline
    - Prints answers and retrieved sources

---

## Setup Instructions

### 1. Prerequisites

- Python 3.10+ recommended
- An OpenAI API key

### 2. Clone and install

```bash
cd /home/hassam/projects
git clone <this-repo> rag-system   # or place files manually
cd rag-system
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure environment

Create a `.env` file from `.env.example`:

```bash
cp .env.example .env
```

Edit `.env` and set:

- **OPENAI_API_KEY**: your API key
- (Optional) **OPENAI_MODEL**: overrides the default model (e.g. `gpt-4o-mini`)
- (Optional) **CHROMA_DB_DIR**: custom directory for Chroma persistence

### 4. Run the Streamlit app

From the project root:

```bash
./run.sh
```

or manually:

```bash
export $(grep -v '^#' .env | xargs -d '\n')
streamlit run ui/streamlit_app.py
```

Open the URL printed in the terminal (usually `http://localhost:8501`).

---

## Tech Stack

- **Language**: Python
- **Libraries**:
  - `langchain`
  - `chromadb`
  - `sentence-transformers`
  - `pypdf`
  - `python-docx` (available for future DOCX support)
  - `streamlit`
  - `tiktoken`
  - `python-dotenv`
  - `openai`
- **LLM**: OpenAI ChatCompletion API
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Database**: ChromaDB (persistent)
- **UI**: Streamlit

---

## How RAG Works

1. **Document ingestion**
   - Users upload **PDF** or **TXT** files via the Streamlit sidebar.
   - `app/ingestion.py` reads the files:
     - PDFs are processed page-by-page using `pypdf.PdfReader`.
     - TXT files are read as a single “page”.

2. **Chunking**
   - Text is split into **overlapping token-based chunks** using `tiktoken`:
     - Chunk size: **800 tokens**
     - Overlap: **120 tokens**
   - For each chunk, we build metadata:
     - `filename`
     - `page_number`
     - `chunk_id`

3. **Embeddings**
   - `app/embeddings.py` loads `sentence-transformers/all-MiniLM-L6-v2`.
   - Each chunk is encoded to a dense embedding vector.

4. **Vector storage**
   - `app/vector_store.py` wraps ChromaDB:
     - `add_documents()` stores:
       - chunk text (`documents`)
       - embedding (`embeddings`)
       - metadata (`metadatas`)
     - `query_documents()` performs similarity search given a query embedding.
   - Data is persisted under `CHROMA_DB_DIR` (default `data/chroma_db`).

5. **Retrieval**
   - `app/retriever.py`:
     - Embeds the user’s question.
     - Queries ChromaDB for the most similar chunks.
     - Optionally applies **hybrid retrieval** (vector + keyword overlap).
     - Returns the **top 3** chunks (with scores and metadata).

6. **RAG answering**
   - `app/rag_pipeline.py`:
     - Builds a system prompt enforcing:
       - “Answer ONLY using the provided context. If the answer is not in the context, say you don't know.”
     - Formats:
       - Retrieved context (with `[Source: filename | page | chunk]` headers)
       - **Conversation memory** (last 3 Q/A turns)
       - Current question
     - Calls the OpenAI ChatCompletion API.
     - Returns:
       - `answer` text
       - `sources` list (filename, page_number, chunk_id)

7. **UI integration**
   - `ui/streamlit_app.py`:
     - Ingestion:
       - Upload documents in the sidebar.
       - Calls `ingest_file_to_chunks()` → `index_chunks()` to populate Chroma.
     - Chat:
       - Text input for questions.
       - Toggle for **Hybrid retrieval**.
       - Displays:
         - Answer
         - Top 3 citations.
       - Maintains **last 3 chat turns** in `st.session_state["chat_history"]`.

---

## Screenshots Placeholder

- **Screenshot 1**: Streamlit UI with sidebar document uploader and main chat area.
- **Screenshot 2**: Example answer with sources listed below.
- **Screenshot 3**: Multiple ingested files and hybrid retrieval enabled.

Replace this section with actual screenshots when available.

---

## Test Questions and Results

The evaluation script `evaluation/test_questions.py` defines 10 example questions and
runs them through the full RAG pipeline.

Example questions include:

- “What is the main topic discussed in the documents?”
- “Summarize the key points from the introduction.”
- “Which sections describe the methodology?”
- “What recommendations or future work are suggested?”

For each question, the script prints:

- **Question**
- **Answer**
- **Retrieved sources** (filename, page_number, chunk_id)
- **Manual evaluation note** placeholder

You can run:

```bash
python -m evaluation.test_questions
```

Then manually review answers and update evaluations as:

- `correct`
- `partial`
- `incorrect`

---

## Failure Cases

Some expected failure or edge cases:

- **Insufficient context**
  - If the relevant information is not in the uploaded documents, the model should
    respond with “I don't know” or a similar phrase.

- **Ambiguous or broad questions**
  - Vague queries (e.g. “Tell me everything”) may lead to generic answers or
    partial coverage of the documents.

- **Very large documents**
  - Ingestion and embedding can take longer for large PDFs or many documents.
  - ChromaDB and the embedding model are designed to scale, but resource limits
    on your machine still apply.

- **Mismatched terminology**
  - If the question uses very different wording from the source documents,
    retrieval may miss relevant chunks (especially if hybrid retrieval is disabled).

- **OCR / bad text extraction**
  - PDFs that rely on poor OCR or have complex layouts may produce noisy text,
    leading to lower-quality context and answers.

---

## Improvements

Possible improvements beyond this baseline implementation:

- **Richer hybrid retrieval**
  - Use BM25 or TF-IDF with specialized libraries for more robust keyword search.
  - Add re-ranking with a cross-encoder model.

- **Support more file types**
  - Add DOCX, HTML, Markdown, and spreadsheets with domain-specific parsing.

- **Better chunking strategies**
  - Use semantic or structure-aware chunking (e.g. by headings, sections).
  - Dynamically adjust chunk size based on content density.

- **Enhanced metadata and filtering**
  - Include section titles, headings, or custom tags in metadata.
  - Filter retrieval by document, section, or date.

- **Caching and cost optimization**
  - Cache LLM answers for repeated questions.
  - Batch queries when running evaluations.

- **Authentication and multi-user support**
  - Add user accounts and isolated workspaces for different users.

---

## Future Work

Ideas for future extensions:

- **Fine-tuned domain models**
  - Integrate domain-specific LLMs or fine-tuned models for specialized tasks
    (e.g., legal, medical, finance).

- **Advanced evaluation**
  - Integrate automated RAG evaluation frameworks (e.g., question-answering benchmarks).
  - Track metrics like answer faithfulness, relevance, and coverage.

- **Monitoring and observability**
  - Log and visualize retrieval performance (e.g., relevance scores, hit/miss rates).
  - Add tools for tracing requests end-to-end.

- **Deployment**
  - Containerize the app with Docker.
  - Deploy to cloud platforms with persistent storage for ChromaDB.

This project provides a solid, modular foundation for experimentation with
Retrieval-Augmented Generation and can be extended to production-grade systems
with additional engineering and infrastructure.

