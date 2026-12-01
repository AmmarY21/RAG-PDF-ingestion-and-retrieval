# PDF RAG — Document Ingestion & Question Answering

A Retrieval-Augmented Generation (RAG) application that lets users upload PDF documents and ask natural-language questions about their contents. The application extracts and chunks PDF text, creates vector embeddings with Google Gemini, stores the vectors in Qdrant, retrieves relevant chunks for a question, and generates a context-grounded answer.

The project uses **FastAPI** for the backend, **Streamlit** for the user interface, and **Inngest** to orchestrate the ingestion and question-answering workflows.

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Configuration](#configuration)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Usage](#usage)
- [Implementation Notes](#implementation-notes)
- [Troubleshooting](#troubleshooting)
- [Future Improvements](#future-improvements)

## Features

- Upload PDF documents through a Streamlit interface.
- Extract text from PDFs using LlamaIndex's `PDFReader`.
- Split extracted text into overlapping chunks.
- Generate document and query embeddings using Google's Gemini embedding model.
- Store and retrieve vectors using Qdrant with cosine similarity.
- Orchestrate ingestion and retrieval-generation tasks as Inngest functions.
- Choose the number of retrieved chunks (`top_k`) when asking a question.
- Generate answers using Google Gemini with an instruction to answer only from the retrieved context.
- Return source identifiers associated with retrieved chunks.

## Architecture

```mermaid
flowchart TD
    A[Streamlit UI] -->|Upload PDF event| B[Inngest]
    B --> C[FastAPI + Inngest Functions]
    C --> D[PDFReader]
    D --> E[SentenceSplitter]
    E --> F[Gemini Embeddings]
    F --> G[(Qdrant Vector Database)]

    A -->|Question + top_k| B
    B --> C
    C --> H[Embed Query]
    H --> G
    G -->|Relevant chunks + source IDs| I[Context Builder]
    I --> J[Google Gemini LLM]
    J --> K[Answer + Sources]
    K --> A
```

## Technology Stack

| Component | Technology | Responsibility |
|---|---|---|
| User interface | Streamlit | PDF upload and question submission |
| API / application server | FastAPI | Hosts the Inngest functions |
| Workflow orchestration | Inngest | Executes ingestion and query workflows |
| PDF extraction | LlamaIndex `PDFReader` | Reads text from PDF files |
| Text chunking | LlamaIndex `SentenceSplitter` | Creates chunks with overlap |
| Embeddings | Google Gemini (`gemini-embedding-001`) | Converts text and questions into vectors |
| Vector database | Qdrant | Stores vectors and retrieves similar chunks |
| Answer generation | Google Gemini | Generates answers from retrieved context |
| Configuration | python-dotenv | Loads environment variables |

## How It Works

### 1. PDF ingestion

1. A user uploads a PDF through the Streamlit interface.
2. The application saves the uploaded file in the local `uploads/` directory.
3. The UI sends an `rag/ingest_pdf` event to Inngest.
4. The ingestion function loads the PDF and extracts its text.
5. `SentenceSplitter` divides the text into chunks using a configured chunk size of **1,000** and overlap of **200**.
6. Gemini generates embeddings for the chunks using `gemini-embedding-001` with a configured output dimensionality of **3,072**.
7. The vectors and their payloads (chunk text and source identifier) are upserted into the Qdrant `docs` collection.

### 2. Question answering

1. The user submits a question and chooses `top_k`.
2. The UI sends an `rag/query_pdf_ai` event to Inngest.
3. The query is embedded using Gemini with the `RETRIEVAL_QUERY` task type.
4. Qdrant retrieves the requested number of nearest vectors.
5. The retrieved chunk text is assembled into a context block.
6. Gemini generates an answer with an instruction to use only the supplied context and to say when the answer cannot be found in the document.
7. The application returns the answer and the source identifiers.

## Project Structure

```text
RAG-PDF-ingestion-and-retrieval/
│
├── main.py                 # FastAPI application and Inngest workflows
├── streamlit_app.py        # Streamlit user interface
├── data_loader.py          # PDF extraction, chunking, and Gemini embeddings
├── vector_db.py            # Qdrant collection, upsert, and search operations
├── custom_types.py         # Pydantic models for workflow data
│
├── src/
│   └── pdf_rag/            # Python package scaffold
│
├── uploads/                # Created at runtime for uploaded PDFs
├── .env                    # Local environment variables (do not commit)
├── .gitignore
├── pyproject.toml
├── uv.lock
├── requirements.txt
└── README.md
```

## Prerequisites

- Python **3.11 or later**.
- A Google Gemini API key.
- Docker Desktop (or another Docker runtime) to run Qdrant locally.
- Node.js/npm or an installed Inngest CLI to run the local Inngest development server.
- Git.

## Configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
INNGEST_API_BASE=http://127.0.0.1:8288/v1
```

`GEMINI_API_KEY` is required. `GEMINI_MODEL` and `INNGEST_API_BASE` have defaults in the application code.

**Security:** Never commit `.env` or expose API keys in source code, screenshots, logs, or public issues. If a key has been committed, revoke it and create a new one.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/AmmarY21/RAG-PDF-ingestion-and-retrieval.git
cd RAG-PDF-ingestion-and-retrieval
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create the `.env` file as described in [Configuration](#configuration).

### 5. Start Qdrant

The application connects to Qdrant at `http://localhost:6333` and creates a collection named `docs` if it does not already exist.

```bash
docker run -d --name pdf-rag-qdrant \
  -p 6333:6333 \
  -p 6334:6334 \
  -v qdrant_storage:/qdrant/storage \
  qdrant/qdrant
```

If the container already exists, start it with:

```bash
docker start pdf-rag-qdrant
```

## Running the Application

Run each service in a separate terminal, with the project virtual environment activated in each terminal.

### 1. Start the Inngest development server

The application uses the local Inngest development server (default address `http://127.0.0.1:8288`).

With the Inngest CLI available:

```bash
npx inngest-cli@latest dev
```

Keep this process running.

### 2. Start the FastAPI backend

```bash
uvicorn main:app --reload
```

The FastAPI application is available at:

- API server: `http://127.0.0.1:8000`
- FastAPI documentation: `http://127.0.0.1:8000/docs`

The Inngest functions are registered with the FastAPI application by the Inngest FastAPI integration.

### 3. Start the Streamlit frontend

In another terminal:

```bash
streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## Usage

1. Open the Streamlit application.
2. Upload a PDF document using the file uploader.
3. Wait for the ingestion workflow to process the document.
4. Enter a question in the question field.
5. Set the number of chunks to retrieve (`top_k`).
6. Submit the question.
7. Review the generated answer and the returned source identifiers.

For a useful first test, upload a document whose contents you know and ask a question with a clearly stated answer. Also test a question whose answer is absent from the document to check the context-only fallback instruction.

## Implementation Notes

- **Chunking:** The current splitter uses `chunk_size=1000` and `chunk_overlap=200`.
- **Embedding dimensions:** The Qdrant collection is configured for 3,072-dimensional vectors. This must remain consistent with the embedding model's output dimensionality.
- **Retrieval:** The current implementation retrieves the nearest `top_k` points using cosine distance. It does not currently apply a score threshold or reranking stage.
- **Source tracking:** Each stored point includes a `source` and `text` payload. The source value is based on the uploaded file name in the current UI flow.
- **Grounding:** The generation prompt instructs Gemini to use only the retrieved context. This is a prompt-level constraint, not a guarantee that a model can never produce an unsupported statement.
- **Local services:** Qdrant and Inngest must be running for the complete workflow to operate locally.

## Troubleshooting

| Problem | Checks |
|---|---|
| Gemini authentication error | Confirm `GEMINI_API_KEY` is present in `.env` and is valid. |
| Cannot connect to Qdrant | Confirm Docker is running and Qdrant is reachable at `http://localhost:6333`. |
| Inngest workflow does not execute | Confirm the Inngest development server and FastAPI backend are both running. |
| Streamlit cannot retrieve workflow output | Check that the Inngest server is reachable at the configured `INNGEST_API_BASE`. |
| No useful answer is returned | Confirm the PDF contains extractable text, ingestion completed successfully, and the question is relevant to the document. |

## Future Improvements

Potential next steps for making the application more robust and production-ready:

- Add document deletion and re-ingestion workflows.
- Use stable document identifiers and prevent duplicate ingestion.
- Improve PDF parsing for scanned documents with OCR support.
- Add metadata filtering and per-document retrieval.
- Add similarity score thresholds and optional reranking.
- Add conversation history and multi-turn question answering.
- Add automated tests for ingestion, retrieval, and API workflows.
- Improve observability, structured logging, and error handling.
- Add Docker Compose for the application and supporting services.
- Add deployment instructions and CI checks.

---

## Author

**Ammar Ragab**

GitHub: [@AmmarY21](https://github.com/AmmarY21)

If you find this project useful, consider giving the repository a star.
