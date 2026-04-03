"""
rag.py
------
Core RAG (Retrieval-Augmented Generation) pipeline.

Steps:
  1. CHUNK  — split document text into overlapping passages
  2. EMBED  — encode passages with sentence-transformers
  3. STORE  — upsert vectors + metadata into Endee
  4. RETRIEVE — on query, embed question and search Endee
  5. GENERATE — call Claude with retrieved context to produce a cited answer
"""

import os
import uuid
import logging
import textwrap
from typing import Optional

import anthropic
from sentence_transformers import SentenceTransformer

from endee_client import EndeeVectorStore

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "5"))
ANTHROPIC_MODEL = "claude-sonnet-4-20250514"

# ── Singletons ─────────────────────────────────────────────────────────────────
_embedder: Optional[SentenceTransformer] = None
_vector_store: Optional[EndeeVectorStore] = None
_anthropic_client: Optional[anthropic.Anthropic] = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def get_vector_store() -> EndeeVectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = EndeeVectorStore()
    return _vector_store


def get_anthropic() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY")
        )
    return _anthropic_client


# ── Step 1: Chunking ───────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks by word boundaries.
    
    A sliding window approach ensures context isn't lost at chunk boundaries.
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start += chunk_size - overlap

    return [c.strip() for c in chunks if c.strip()]


# ── Step 2+3: Embed & Store ────────────────────────────────────────────────────

def ingest_document(
    text: str,
    filename: str,
    doc_id: Optional[str] = None,
) -> dict:
    """
    Full ingestion pipeline: chunk → embed → upsert into Endee.

    Returns metadata about the ingested document.
    """
    doc_id = doc_id or str(uuid.uuid4())
    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("Document produced no text chunks after splitting.")

    embedder = get_embedder()
    store = get_vector_store()

    logger.info(f"Embedding {len(chunks)} chunks from '{filename}'...")
    embeddings = embedder.encode(chunks, show_progress_bar=False).tolist()

    records = []
    chunk_ids = []
    for i, (chunk, vector) in enumerate(zip(chunks, embeddings)):
        chunk_id = f"{doc_id}__chunk_{i}"
        chunk_ids.append(chunk_id)
        records.append({
            "id": chunk_id,
            "vector": vector,
            "meta": {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "text": chunk,  # store raw text for retrieval
            },
        })

    store.upsert_chunks(records)

    return {
        "doc_id": doc_id,
        "filename": filename,
        "chunks": len(chunks),
        "chunk_ids": chunk_ids,
    }


# ── Step 4: Retrieve ───────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Embed the query and search Endee for the most similar document chunks.
    
    Returns list of result dicts: {id, similarity, text, filename, doc_id}
    """
    embedder = get_embedder()
    store = get_vector_store()

    query_vector = embedder.encode([query], show_progress_bar=False)[0].tolist()
    raw_results = store.search(query_vector, top_k=top_k)

    results = []
    for r in raw_results:
        meta = r.get("meta", {})
        results.append({
            "id": r.get("id", ""),
            "similarity": round(r.get("similarity", 0.0), 4),
            "text": meta.get("text", ""),
            "filename": meta.get("filename", "unknown"),
            "doc_id": meta.get("doc_id", ""),
            "chunk_index": meta.get("chunk_index", 0),
        })

    return results


# ── Step 5: Generate ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
    You are TechMind, a knowledgeable AI assistant that answers questions
    based strictly on the provided context passages.

    Rules:
    - Only use information from the <context> block below.
    - If the answer isn't in the context, say "I don't have enough information to answer that."
    - Always cite your sources by referencing the [Source N] labels.
    - Be concise, accurate, and helpful.
    - Format answers clearly with bullet points where appropriate.
""").strip()


def generate_answer(query: str, context_chunks: list[dict]) -> dict:
    """
    Generate a RAG answer by prompting Claude with retrieved context.

    Returns: {answer, sources}
    """
    if not context_chunks:
        return {
            "answer": "No relevant documents found. Please ingest some documents first.",
            "sources": [],
        }

    # Build numbered context block
    context_parts = []
    for i, chunk in enumerate(context_chunks):
        context_parts.append(
            f"[Source {i+1}] (from: {chunk['filename']}, similarity: {chunk['similarity']})\n"
            f"{chunk['text']}"
        )
    context_text = "\n\n---\n\n".join(context_parts)

    user_message = f"""<context>
{context_text}
</context>

Question: {query}

Please answer based on the context above and cite your sources using [Source N] notation."""

    client = get_anthropic()
    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    answer_text = response.content[0].text if response.content else "No response generated."

    sources = [
        {
            "source_num": i + 1,
            "filename": chunk["filename"],
            "similarity": chunk["similarity"],
            "excerpt": chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"],
        }
        for i, chunk in enumerate(context_chunks)
    ]

    return {"answer": answer_text, "sources": sources}


# ── Full RAG Query ─────────────────────────────────────────────────────────────

def rag_query(query: str, top_k: int = TOP_K) -> dict:
    """
    End-to-end RAG: retrieve from Endee then generate with Claude.
    """
    context_chunks = retrieve(query, top_k=top_k)
    result = generate_answer(query, context_chunks)
    result["query"] = query
    result["chunks_retrieved"] = len(context_chunks)
    return result
