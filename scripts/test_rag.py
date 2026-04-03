#!/usr/bin/env python3
"""
scripts/test_rag.py
--------------------
Integration tests for the TechMind RAG system.

Run after `python scripts/ingest_samples.py` to verify the full pipeline.

Usage:
  python scripts/test_rag.py [--api-url http://localhost:8000]
"""

import sys
import argparse
import httpx

TEST_QUESTIONS = [
    "What is HNSW and how does it work?",
    "How does chunking affect retrieval quality in RAG?",
    "What SIMD optimizations does Endee support?",
    "What is the difference between cosine similarity and L2 distance?",
    "How do I install Endee using Docker?",
]


def test_health(api_url: str) -> bool:
    try:
        r = httpx.get(f"{api_url}/health", timeout=10)
        r.raise_for_status()
        print(f"  ✓ Health check passed: {r.json()}")
        return True
    except Exception as e:
        print(f"  ✗ Health check failed: {e}")
        return False


def test_list_docs(api_url: str) -> bool:
    try:
        r = httpx.get(f"{api_url}/documents", timeout=10)
        r.raise_for_status()
        data = r.json()
        print(f"  ✓ Found {data['total']} indexed documents")
        for doc in data["documents"]:
            print(f"    - {doc['filename']} ({doc['chunks']} chunks)")
        return data["total"] > 0
    except Exception as e:
        print(f"  ✗ List documents failed: {e}")
        return False


def test_query(api_url: str, question: str) -> bool:
    try:
        r = httpx.post(
            f"{api_url}/query",
            json={"question": question, "top_k": 3},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        print(f"  ✓ Q: {question[:60]}...")
        print(f"    Chunks retrieved: {data['chunks_retrieved']}")
        print(f"    Answer preview: {data['answer'][:120]}...")
        return True
    except Exception as e:
        print(f"  ✗ Query failed for '{question[:40]}...': {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://localhost:8000")
    args = parser.parse_args()
    api_url = args.api_url.rstrip("/")

    print(f"\n🧪 TechMind RAG Integration Tests ({api_url})\n")
    passed = 0
    total = 0

    print("1. Health Check")
    total += 1
    if test_health(api_url):
        passed += 1

    print("\n2. Document List")
    total += 1
    has_docs = test_list_docs(api_url)
    if has_docs:
        passed += 1
    else:
        print("  ⚠ No documents found. Run: python scripts/ingest_samples.py")

    if has_docs:
        print("\n3. RAG Query Tests")
        for q in TEST_QUESTIONS:
            total += 1
            if test_query(api_url, q):
                passed += 1

    print(f"\n{'='*50}")
    print(f"Results: {passed}/{total} tests passed")
    if passed == total:
        print("🎉 All tests passed!")
        sys.exit(0)
    else:
        print("⚠ Some tests failed. Check backend logs.")
        sys.exit(1)


if __name__ == "__main__":
    main()
