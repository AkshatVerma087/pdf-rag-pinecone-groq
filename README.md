# PDF RAG Chatbot (Learning Project)

This project is built for learning purposes, and this is my first RAG (Retrieval-Augmented Generation) system.

It indexes a PDF into Pinecone and answers questions using:
- Gemini embeddings (`gemini-embedding-001`) for retrieval vectors
- Pinecone for vector search
- Groq Cloud for final answer generation

## Project Files

- `index.js`: Loads PDF, chunks text, creates embeddings, stores vectors in Pinecone
- `query.js`: Retrieves relevant chunks from Pinecone and generates answers with Groq
- `Dsa.pdf`: Source document

## Prerequisites

- Node.js 20+
- Pinecone index with dimension `768`
- API keys for:
  - Gemini
  - Pinecone
  - Groq

## Installation

```bash
npm install
```

## Environment Variables

Create `.env` in the project root with:

```env
GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENVIRONMENT=your_pinecone_environment
PINECONE_INDEX_NAME=your_index_name
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.1-8b-instant
```

## Step 1: Index the PDF

```bash
node index.js
```

This will:
1. Load `Dsa.pdf`
2. Split it into chunks
3. Create 768-d vectors
4. Upsert vectors into Pinecone

## Step 2: Ask Questions

One-shot query:

```bash
node query.js "what is avl tree?"
```

Interactive mode:

```bash
node query.js
```

Type `exit` to quit.

## Notes

- If Groq is unavailable or rate-limited, the app falls back to returning top relevant snippets.
- Re-index only when your source PDF changes.
- Since this is a learning project, code is intentionally simple and easy to follow.
