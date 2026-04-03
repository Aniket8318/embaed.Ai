"""
main.py
-------
TechMind RAG — FastAPI Backend

Endpoints:
  POST /ingest          — Upload and index a document
  POST /query           — Ask a question (full RAG pipeline)
  GET  /documents       — List all ingested documents
  DELETE /documents/{id} — Remove a document from the index
  GET  /health          — Health check
"""

import os
import io
import json
import logging
import uuid
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from rag import ingest_document, rag_query
from endee_client import EndeeVectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="TechMind RAG API",
    description="RAG-powered document Q&A using Endee vector database + Claude",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory document registry ───────────────────────────────────────────────
# In production, persist this to a DB (SQLite, Postgres, etc.)
# For this demo we keep it in memory.
_documents: dict[str, dict] = {}


# ── Models ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: list[dict]
    chunks_retrieved: int


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Basic liveness check."""
    return {"status": "ok", "service": "TechMind RAG", "vector_db": "Endee"}


@app.post("/ingest")
async def ingest(
    file: UploadFile = File(...),
    description: Optional[str] = Form(None),
):
    """
    Upload a document (TXT or MD) and index it into Endee.

    The backend will:
      1. Read the file content
      2. Chunk into overlapping passages
      3. Embed each chunk with sentence-transformers (all-MiniLM-L6-v2)
      4. Upsert vectors + metadata into Endee
    """
    filename = file.filename or "untitled.txt"
    allowed_types = {".txt", ".md", ".markdown"}
    ext = os.path.splitext(filename)[1].lower()

    if ext not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {', '.join(allowed_types)}"
        )

    content_bytes = await file.read()
    try:
        text = content_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be UTF-8 encoded text.")

    if len(text.strip()) < 20:
        raise HTTPException(status_code=400, detail="File content is too short to index.")

    doc_id = str(uuid.uuid4())

    try:
        result = ingest_document(text=text, filename=filename, doc_id=doc_id)
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    # Register document in memory
    _documents[doc_id] = {
        "doc_id": doc_id,
        "filename": filename,
        "description": description or "",
        "chunks": result["chunks"],
        "chunk_ids": result["chunk_ids"],
        "size_bytes": len(content_bytes),
        "preview": text[:300].strip(),
    }

    return {
        "message": f"Successfully indexed '{filename}'",
        "doc_id": doc_id,
        "chunks_created": result["chunks"],
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Ask a question. Returns a RAG-generated answer with cited sources.

    The pipeline:
      1. Embed the question with sentence-transformers
      2. Query Endee for the top-K most similar chunks (cosine similarity)
      3. Pass retrieved chunks as context to Claude
      4. Return the grounded answer with source citations
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="ANTHROPIC_API_KEY not set. Please configure it in your .env file."
        )

    try:
        result = rag_query(query=request.question, top_k=request.top_k)
    except Exception as e:
        logger.error(f"RAG query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

    return result


@app.get("/documents")
async def list_documents():
    """List all documents currently indexed in Endee."""
    docs = []
    for doc in _documents.values():
        docs.append({
            "doc_id": doc["doc_id"],
            "filename": doc["filename"],
            "description": doc["description"],
            "chunks": doc["chunks"],
            "size_bytes": doc["size_bytes"],
            "preview": doc["preview"],
        })
    return {"documents": docs, "total": len(docs)}


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Remove a document and all its chunks from the Endee index."""
    if doc_id not in _documents:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    doc = _documents[doc_id]
    chunk_ids = doc.get("chunk_ids", [])

    try:
        store = EndeeVectorStore()
        deleted = store.delete_document(doc_id=doc_id, chunk_ids=chunk_ids)
    except Exception as e:
        logger.error(f"Delete failed: {e}")
        raise HTTPException(status_code=500, detail=f"Delete failed: {str(e)}")

    del _documents[doc_id]
    return {"message": f"Deleted '{doc['filename']}' ({deleted} chunks removed)"}


@app.get("/stats")
async def stats():
    """Get index statistics from Endee."""
    try:
        store = EndeeVectorStore()
        index_stats = store.get_index_stats()
        return {
            "documents_indexed": len(_documents),
            "total_chunks": sum(d["chunks"] for d in _documents.values()),
            "endee_index": index_stats,
        }
    except Exception as e:
        return {"error": str(e)}
