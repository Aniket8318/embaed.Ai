# 🧠 TechMind RAG — AI Knowledge Assistant powered by Endee

> A production-ready **Retrieval-Augmented Generation (RAG)** application that lets you chat with your documents. Built on [Endee](https://github.com/endee-io/endee) — a blazing-fast open-source vector database capable of handling 1B+ vectors on a single node.

---

## 📸 Overview

TechMind RAG is a full-stack AI assistant that:

1. **Ingests** documents (PDF, TXT, Markdown) into Endee as semantic vector embeddings
2. **Retrieves** the most relevant context chunks using Endee's HNSW-based similarity search
3. **Generates** grounded, cited answers using Claude (Anthropic) via RAG

This demonstrates how Endee serves as a high-performance drop-in vector store in a real AI workflow, replacing heavier alternatives with a single-binary, self-hosted solution.

---

## 🏗️ System Design

```
┌─────────────────────────────────────────────────────────────────┐
│                        TechMind RAG                              │
│                                                                   │
│  ┌──────────┐    ┌──────────────┐    ┌────────────────────────┐  │
│  │  User    │───▶│  FastAPI     │───▶│   Ingest Pipeline      │  │
│  │  Query   │    │  Backend     │    │  (chunk → embed → upsert│  │
│  └──────────┘    └──────┬───────┘    └───────────┬────────────┘  │
│                         │                         │               │
│                         ▼                         ▼               │
│                  ┌──────────────┐    ┌────────────────────────┐  │
│                  │  RAG Chain   │    │   Endee Vector DB       │  │
│                  │  (Retrieve + │◀───│   (HNSW Index,          │  │
│                  │   Generate)  │    │    cosine similarity)   │  │
│                  └──────┬───────┘    └────────────────────────┘  │
│                         │                                          │
│                         ▼                                          │
│                  ┌──────────────┐                                  │
│                  │  Claude API  │                                  │
│                  │  (Answer +   │                                  │
│                  │   Citations) │                                  │
│                  └──────────────┘                                  │
│                                                                   │
│  Frontend: Vanilla HTML/CSS/JS (no framework needed)              │
└─────────────────────────────────────────────────────────────────┘
```

### How Endee is Used

| Step | Action | Endee API |
|------|--------|-----------|
| Startup | Create a `documents` index (dim=384, cosine, INT8) | `client.create_index()` |
| Ingest | Chunk docs → embed → store with metadata | `index.upsert()` |
| Query | Embed user question → find top-K similar chunks | `index.query()` |
| Delete | Remove all chunks for a document | `index.delete()` |

Endee's HNSW index provides **sub-millisecond** nearest-neighbor search even with millions of vectors, making it ideal for low-latency RAG retrieval.

---

## 🚀 Features

- 📄 **Document Ingestion** — Upload TXT, PDF (text-based), or Markdown files
- 🔍 **Semantic Search** — Find relevant passages using cosine similarity in Endee
- 🤖 **RAG Answers** — Claude generates answers grounded in retrieved context
- 📚 **Source Citations** — Every answer shows which document chunks were used
- 🗂️ **Index Management** — List, inspect, and delete ingested documents
- ⚡ **Fast Retrieval** — Endee's HNSW index ensures < 5ms vector search
- 🐳 **Docker-first** — Endee runs via a single `docker compose up` command

---

## 📁 Project Structure

```
endee-rag-assistant/
├── README.md
├── docker-compose.yml          # Endee + backend together
├── .env.example                # Environment variables template
├── backend/
│   ├── main.py                 # FastAPI app (ingest, query, manage)
│   ├── rag.py                  # RAG pipeline (chunk, embed, retrieve, generate)
│   ├── endee_client.py         # Endee wrapper (index management)
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   └── index.html              # Single-file UI (no framework)
├── scripts/
│   ├── ingest_samples.py       # Seed sample documents
│   └── test_rag.py             # Integration test
├── data/
│   └── sample_docs/            # Sample knowledge base documents
│       ├── vector_databases.md
│       ├── rag_guide.md
│       └── endee_overview.md
└── docs/
    └── architecture.md
```

---

## ⚙️ Prerequisites

| Tool | Version |
|------|---------|
| Docker + Docker Compose | v2+ |
| Python | 3.10+ |
| Anthropic API Key | — |

---

## 🛠️ Setup Instructions

### 1. Prerequisites



### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### 3. Start Endee Vector Database

```bash
# Start Endee (and the backend) with Docker Compose
docker compose up -d

# Verify Endee is running
curl http://localhost:8080/api/v1/index/list
# Expected: {"indexes":[]}
```

### 4. Install Backend Dependencies (for local dev)

```bash
cd backend
pip install -r requirements.txt
```

### 5. Run the Backend Locally (alternative to Docker)

```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 6. Seed Sample Documents

```bash
python scripts/ingest_samples.py
```

### 7. Open the Frontend

Open `frontend/index.html` in your browser, or serve it:

```bash
python -m http.server 3000 --directory frontend
# Visit http://localhost:3000
```


## 🔌 API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/ingest` | POST | Upload and index a document |
| `/query` | POST | Ask a question (RAG) |
| `/documents` | GET | List all indexed documents |
| `/documents/{id}` | DELETE | Remove a document from index |
| `/health` | GET | Service health check |

---

## 🧪 Run Tests

```bash
python scripts/test_rag.py
```

---

## 🐳 Docker Compose (Full Stack)

```bash
# Start everything (Endee + backend)
docker compose up -d

# View logs
docker compose logs -f

# Stop everything
docker compose down
```

---

## 💡 Why Endee?

| Feature | Endee | Alternatives |
|---------|-------|-------------|
| Deployment | Single Docker container | Complex clusters |
| Scale | 1B vectors / node | Typically much less |
| Speed | Sub-ms HNSW search | Varies |
| License | Apache 2.0 | Often commercial |
| SDK | Python, TS, Java, Go | Varies |

Endee's simplicity means **zero infrastructure overhead** — perfect for teams that want vector search without managing a distributed system.

---

## 📜 License

MIT License — see [LICENSE](LICENSE)

---

## 🙏 Acknowledgements

- [Endee](https://github.com/endee-io/endee) — High-performance vector database
- [Anthropic Claude](https://anthropic.com) — LLM for answer generation
- [sentence-transformers](https://www.sbert.net/) — Embedding model (all-MiniLM-L6-v2)
- [FastAPI](https://fastapi.tiangolo.com/) — Backend framework
