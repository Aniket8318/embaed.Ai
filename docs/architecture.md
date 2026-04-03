# TechMind RAG — Architecture Deep Dive

## Overview

TechMind RAG is a complete Retrieval-Augmented Generation system where **Endee** serves as the vector database backbone. This document explains design decisions, data flow, and how Endee is used at each stage.

## Component Diagram

```
User Browser
    │
    │ HTTP (fetch API)
    ▼
FastAPI Backend (Python)
    │
    ├── POST /ingest ──────────────────────────────────┐
    │   │                                              │
    │   ├── 1. Read file (TXT/MD)                     │
    │   ├── 2. Chunk text (sliding window, 500 words)  │
    │   ├── 3. Embed chunks (sentence-transformers)    │
    │   └── 4. Upsert to Endee ──────────────────────►│
    │                                                  │
    ├── POST /query ────────────────────────────────── │
    │   │                                              │
    │   ├── 1. Embed query (same model)                │
    │   ├── 2. Search Endee (top-K cosine) ◄──────────┘
    │   ├── 3. Build context from results              │
    │   └── 4. Generate with Claude API               │
    │                                                  │
    └── GET/DELETE /documents ─────────► Registry      │
                                                       │
                                                       ▼
                                               Endee Vector DB
                                               (HNSW index, INT8)
                                               port 8080
                                               Docker container
```

## Endee Index Configuration

```python
client.create_index(
    name="rag_documents",
    dimension=384,          # all-MiniLM-L6-v2 output size
    space_type="cosine",    # semantic similarity metric
    precision=Precision.INT8  # 4x memory reduction
)
```

**Why INT8?** A single 384-dim float32 vector = 1,536 bytes. With INT8 quantization, it's 384 bytes — 4x smaller. For 200,000 chunks, this saves ~230MB of RAM with only ~1-2% accuracy loss. Endee handles dequantization transparently at query time.

**Why cosine?** Sentence embedding models normalize vectors to unit length. For unit vectors, cosine similarity and dot product are equivalent. Cosine is robust to embedding magnitude variations and gives clean [0, 1] similarity scores.

## Chunking Strategy

```
Original document:
"ABCDEFGH IJKLMNOP QRSTUVWX YZ..."
                                      CHUNK_SIZE=500 words
                                      OVERLAP=50 words

Chunk 0: words 0-499
Chunk 1: words 450-949    ← 50-word overlap with Chunk 0
Chunk 2: words 900-1399   ← 50-word overlap with Chunk 1
...
```

**Why overlap?** A query that matches content at a chunk boundary won't fail to retrieve both sides — the overlapping windows ensure the relevant passage always appears in at least one chunk.

## Vector ID Schema

Each chunk gets a unique ID encoding both document and position:

```
{doc_uuid}__chunk_{index}

Example:
"a3f7b2c1-4d5e-....__chunk_0"
"a3f7b2c1-4d5e-....__chunk_1"
```

This makes it easy to bulk-delete all chunks for a document when a user removes it.

## Metadata Schema

Every vector stored in Endee carries metadata:

```json
{
  "doc_id": "a3f7b2c1-4d5e-4f6a-b7c8-d9e0f1a2b3c4",
  "filename": "vector_databases.md",
  "chunk_index": 3,
  "total_chunks": 12,
  "text": "HNSW (Hierarchical Navigable Small World) is the most widely used..."
}
```

The `text` field is the raw chunk content, retrieved alongside the similarity score and used as context for Claude.

## RAG Prompt Design

The Claude prompt is structured to:
1. Ground the model strictly in provided context (reduces hallucination)
2. Require source citations (increases transparency)
3. Admit uncertainty gracefully when context is insufficient

```
[System]
You are TechMind. Answer only using the <context> block.
Cite sources as [Source N]. Admit if you don't know.

[User]
<context>
[Source 1] (from: vector_databases.md, similarity: 0.89)
HNSW is a graph-based algorithm...

[Source 2] (from: endee_overview.md, similarity: 0.84)
Endee uses HNSW for its primary index...
</context>

Question: What algorithm does Endee use for vector indexing?
```

## Latency Profile

| Step | Typical Latency |
|------|----------------|
| Query embedding (local CPU) | 8-20ms |
| Endee HNSW search (top-5) | 1-5ms |
| Claude API response | 800-2500ms |
| **Total** | **~1-3 seconds** |

Endee's HNSW search is the fastest step by far. The bottleneck is always the LLM call.

## Scaling Considerations

This demo uses an in-memory document registry. For production:

- **Document registry**: Replace `_documents` dict with SQLite or PostgreSQL
- **Authentication**: Add JWT/API key middleware to FastAPI
- **Multi-tenancy**: Use separate Endee indexes per user/tenant
- **Embedding caching**: Cache embeddings for frequently asked queries
- **Async ingestion**: Move ingestion to a background task queue (Celery, ARQ)

## Security Notes

- Never store PII in Endee metadata in production
- Use `NDD_AUTH_TOKEN` to protect the Endee REST API
- Consider encrypting the Endee data volume at rest
- Scope document access per user with metadata filters
