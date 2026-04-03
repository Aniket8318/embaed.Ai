#!/usr/bin/env python3
"""
scripts/ingest_samples.py
--------------------------
Seeds the TechMind RAG system with sample documents from data/sample_docs/.

Usage:
  python scripts/ingest_samples.py [--api-url http://localhost:8000]
"""

import sys
import argparse
import pathlib
import httpx

SAMPLE_DOCS_DIR = pathlib.Path(__file__).parent.parent / "data" / "sample_docs"


def ingest_file(api_url: str, filepath: pathlib.Path) -> dict:
    with open(filepath, "rb") as f:
        response = httpx.post(
            f"{api_url}/ingest",
            files={"file": (filepath.name, f, "text/plain")},
            timeout=120,
        )
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser(description="Seed sample documents into TechMind RAG")
    parser.add_argument("--api-url", default="http://localhost:8000", help="Backend API URL")
    args = parser.parse_args()

    if not SAMPLE_DOCS_DIR.exists():
        print(f"ERROR: Sample docs directory not found: {SAMPLE_DOCS_DIR}")
        sys.exit(1)

    docs = list(SAMPLE_DOCS_DIR.glob("*.md")) + list(SAMPLE_DOCS_DIR.glob("*.txt"))

    if not docs:
        print("No sample documents found.")
        sys.exit(1)

    print(f"Found {len(docs)} sample documents. Ingesting into {args.api_url}...\n")

    for doc in docs:
        print(f"  → Ingesting '{doc.name}'...")
        try:
            result = ingest_file(args.api_url, doc)
            print(f"    ✓ {result['chunks_created']} chunks indexed (doc_id: {result['doc_id'][:8]}...)")
        except Exception as e:
            print(f"    ✗ Failed: {e}")

    print("\n✅ Sample ingestion complete!")
    print(f"\nTry asking questions at: {args.api_url}/docs")
    print("Example questions:")
    print("  - 'What is HNSW and why is it used in vector databases?'")
    print("  - 'How does chunking affect RAG quality?'")
    print("  - 'How do I install Endee with Docker?'")


if __name__ == "__main__":
    main()
