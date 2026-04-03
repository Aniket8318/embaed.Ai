"""
endee_client.py
---------------
Thin wrapper around the Endee Python SDK for the RAG assistant.
Handles index lifecycle, upsert, query, and delete operations.
"""

import os
import logging
from typing import Optional
from endee import Endee, Precision

logger = logging.getLogger(__name__)

# Index configuration
INDEX_NAME = "rag_documents"
VECTOR_DIMENSION = 384  # all-MiniLM-L6-v2 output dimension
SPACE_TYPE = "cosine"   # cosine similarity for semantic search


class EndeeVectorStore:
    """Manages Endee vector database operations for the RAG pipeline."""

    def __init__(self):
        base_url = os.getenv("ENDEE_BASE_URL", "http://localhost:8080/api/v1")
        auth_token = os.getenv("ENDEE_AUTH_TOKEN", "")

        self.client = Endee(auth_token if auth_token else None)
        self.client.set_base_url(base_url)
        self._ensure_index()

    def _ensure_index(self):
        """Create the RAG index if it doesn't already exist."""
        try:
            indexes = self.client.list_indexes()
            existing_names = [idx.get("name") for idx in (indexes or [])]

            if INDEX_NAME not in existing_names:
                logger.info(f"Creating Endee index: {INDEX_NAME} (dim={VECTOR_DIMENSION})")
                self.client.create_index(
                    name=INDEX_NAME,
                    dimension=VECTOR_DIMENSION,
                    space_type=SPACE_TYPE,
                    precision=Precision.INT8,  # INT8 quantization: 4x smaller, ~2% accuracy trade-off
                )
                logger.info("Index created successfully.")
            else:
                logger.info(f"Using existing Endee index: {INDEX_NAME}")

            self.index = self.client.get_index(name=INDEX_NAME)

        except Exception as e:
            logger.error(f"Failed to initialize Endee index: {e}")
            raise

    def upsert_chunks(self, chunks: list[dict]) -> int:
        """
        Upsert document chunks into Endee.

        Each chunk must have:
          - id: str            (unique chunk identifier)
          - vector: list[float] (embedding vector, dim=384)
          - meta: dict          (arbitrary metadata: source, text, doc_id, etc.)

        Returns number of chunks upserted.
        """
        if not chunks:
            return 0

        vectors = [
            {
                "id": chunk["id"],
                "vector": chunk["vector"],
                "meta": chunk["meta"],
            }
            for chunk in chunks
        ]

        self.index.upsert(vectors)
        logger.info(f"Upserted {len(vectors)} chunks into Endee.")
        return len(vectors)

    def search(self, query_vector: list[float], top_k: int = 5) -> list[dict]:
        """
        Semantic search: find top-K most similar chunks to a query vector.

        Returns list of result dicts with id, similarity, and meta fields.
        """
        results = self.index.query(vector=query_vector, top_k=top_k)
        return results or []

    def delete_document(self, doc_id: str, chunk_ids: list[str]) -> int:
        """
        Delete all chunks belonging to a document.

        Returns number of chunks deleted.
        """
        if not chunk_ids:
            return 0

        for chunk_id in chunk_ids:
            try:
                self.index.delete(chunk_id)
            except Exception as e:
                logger.warning(f"Could not delete chunk {chunk_id}: {e}")

        logger.info(f"Deleted {len(chunk_ids)} chunks for doc_id={doc_id}")
        return len(chunk_ids)

    def get_index_stats(self) -> dict:
        """Return stats about the current index."""
        try:
            info = self.client.get_index(name=INDEX_NAME)
            return {
                "name": INDEX_NAME,
                "dimension": VECTOR_DIMENSION,
                "space_type": SPACE_TYPE,
                "precision": "INT8",
                "info": str(info),
            }
        except Exception as e:
            return {"error": str(e)}
