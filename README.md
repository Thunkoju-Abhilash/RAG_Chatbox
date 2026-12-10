# Mini RAG Chatbot

A cloud-based Retrieval-Augmented Generation chatbot
that answers questions from PDF documents and pasted text,
with semantic retrieval, reranking and source citations.

## Features

- PDF upload and pasted text support
- Cloud-hosted Pinecone vector database
- Semantic search and BGE reranking
- LLM-based grounded answers
- Inline citations and source excerpts
- No-answer handling
- Response time, token usage and cost estimation
- Session-isolated document storage and chat history

## System Architecture

```mermaid
flowchart TD
    A[PDF or Pasted Text] --> B[Text Extraction]
    B --> C[Token-based Chunking]
    C --> D[MiniLM Embeddings]
    D --> E[(Pinecone Cloud)]
    F[User Question] --> G[Query Embedding]
    G --> E
    E --> H[Top-8 Retrieval]
    H --> I[BGE Reranker]
    I --> J[Top-4 Chunks]
    J --> K[Groq LLM]
    K --> L[Answer with Citations]
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Frontend | Streamlit |
| Embeddings | all-MiniLM-L6-v2 |
| Vector Database | Pinecone Cloud |
| Reranker | BAAI/bge-reranker-base |
| LLM | Groq GPT-OSS 20B |
| Framework | LangChain |

## Configuration

- Index name: rag-chatbox-384
- Vector dimension: 384
- Similarity metric: Cosine
- Chunk size: 220 tokens
- Chunk overlap: 30 tokens (13.6%)
- Retriever: Top-8
- Reranker: Top-4
- Metadata: title, page, section, chunk ID and position

The chunk size is selected to accommodate the input
length limit of the MiniLM embedding model.

Each document set uses a session-specific namespace.
Deterministic vector IDs support repeatable upserts.

## Installation

Install dependencies:

pip install -r requirements.txt

Create a .env file using .env.example and configure
the Groq and Pinecone API keys.

Run the application:

python -m streamlit run app.py

## Evaluation

Six gold-standard questions are used to evaluate
answer correctness and no-answer handling.

Two initial cases were successfully verified.
Additional evaluation results will be recorded
after testing.

## Remarks

- The first request may be slower due to model loading.
- Local reranking avoids an additional API dependency.
- Scanned PDFs without a text layer require OCR.
- Cost estimates cover LLM token usage only.
- Citation IDs are validated, but semantic accuracy
  still requires evaluation.
- Cloud documents should be deleted after testing.