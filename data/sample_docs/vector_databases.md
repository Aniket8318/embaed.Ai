# Vector Databases: A Comprehensive Guide

## What is a Vector Database?

A vector database is a specialized database system designed to store, index, and query high-dimensional vector embeddings efficiently. Unlike traditional relational databases that store structured data in rows and columns, vector databases are optimized for similarity search operations on dense numerical vectors.

Vector databases have become essential infrastructure for modern AI applications, powering everything from semantic search engines to recommendation systems and retrieval-augmented generation (RAG) pipelines.

## How Vector Embeddings Work

Vector embeddings are numerical representations of data (text, images, audio, etc.) produced by machine learning models. A text embedding model like sentence-transformers encodes the semantic meaning of a sentence into a fixed-length vector, typically 384 to 1536 dimensions.

Two semantically similar pieces of text will produce vectors that are close together in the embedding space, while unrelated text will produce vectors that are far apart. This property allows vector databases to perform "semantic search" — finding documents that are conceptually similar to a query, even if they share no exact keywords.

## HNSW: The Standard Index for Vector Search

HNSW (Hierarchical Navigable Small World) is the most widely used indexing algorithm for approximate nearest neighbor (ANN) search. It works by building a multi-layer graph structure where:

- Each layer is a skip-list-like structure with progressively fewer nodes at higher layers
- Navigating from coarse upper layers to dense lower layers allows fast traversal
- During query time, the algorithm greedily navigates the graph toward the query vector

HNSW achieves an excellent balance between search speed (milliseconds for billions of vectors), recall (typically 95-99%), and build time. It is the default index type in Endee, Pinecone, Weaviate, and most modern vector databases.

Key HNSW parameters:
- **M** (connections per node): Higher M = better recall but more memory
- **ef_construction**: Quality of graph at build time; higher = slower build but better recall
- **ef** (search parameter): Higher ef = better recall at query time but slower search

## Distance Metrics

Vector databases support multiple distance metrics for measuring similarity:

- **Cosine similarity**: Measures the angle between vectors; ideal for text embeddings where magnitude doesn't matter
- **Euclidean (L2) distance**: Raw Euclidean distance; common for image embeddings
- **Inner product (dot product)**: Used for maximum inner product search; common in recommendation systems
- **Hamming distance**: For binary vectors

For text-based RAG applications, cosine similarity is almost always the correct choice because sentence embedding models are trained to encode meaning in the direction of the vector, not its magnitude.

## Quantization and Compression

Storing full 32-bit float vectors for millions of documents consumes substantial memory. Vector databases use quantization to compress vectors:

- **INT8 quantization**: Reduces each float32 (4 bytes) to int8 (1 byte), saving 75% memory with only ~1-2% accuracy loss
- **Binary quantization**: Reduces to 1 bit per dimension, 32x compression
- **Product quantization (PQ)**: Splits vectors into sub-vectors, each quantized separately

Endee supports INT8 and INT16 quantization out of the box, enabling a 384-dimension vector to be stored in just 384 bytes instead of 1,536 bytes.

## Metadata Filtering

Modern vector databases support hybrid search: combining semantic vector similarity with traditional metadata filters. For example, you can find the top 10 documents semantically similar to a query AND published after 2023 AND tagged as "technical". This is crucial for production RAG systems where you need to scope retrieval to relevant document subsets.

## Scaling Vector Databases

Vector databases face unique scaling challenges:
- Indexes must fit in memory for fast search
- Graph-based indexes (HNSW) are expensive to distribute across nodes
- Write performance must not degrade read latency

Endee addresses this by optimizing single-node performance to handle up to 1 billion vectors, reducing the need for complex distributed setups in many use cases.

## Popular Vector Databases Compared

| Database | Open Source | Max Scale | Deployment |
|----------|-------------|-----------|------------|
| Endee | Yes (Apache 2.0) | 1B vectors/node | Self-hosted, Docker |
| Pinecone | No | Managed | Cloud only |
| Weaviate | Yes | Distributed | Self-hosted/Cloud |
| Qdrant | Yes | Distributed | Self-hosted/Cloud |
| Milvus | Yes | Distributed | Complex cluster |
| ChromaDB | Yes | Small scale | Embedded |

Endee stands out for its simplicity: a single Docker container, zero cluster management, and performance competitive with much more complex systems.
