# Endee Vector Database: Overview and Technical Guide

## About Endee

Endee (nD) is a high-performance, open-source vector database built for AI applications. It is designed to handle up to 1 billion vectors on a single node, delivering significant performance gains through optimized indexing and SIMD-accelerated execution. Endee is also available as a managed cloud service at endee.io.

The project is licensed under the Apache License 2.0, making it free to use in commercial applications. It is written primarily in C++ (96%) for maximum performance, with shell and CMake build scripts.

## Key Capabilities

### Scale
- Handles up to 1 billion vectors on a single node
- No cluster management required for most use cases
- Persistent storage with Docker volumes

### Performance
- HNSW (Hierarchical Navigable Small World) index for sub-millisecond nearest-neighbor search
- SIMD acceleration: AVX2, AVX512, NEON (Apple Silicon), and SVE2 support
- INT8 and INT16 quantization to reduce memory footprint by 4x

### Developer Experience
- Official SDKs: Python, TypeScript, Java, Go
- Simple REST API
- Docker deployment in minutes
- Built-in web dashboard at http://localhost:8080

## Architecture

Endee runs as a single server process (the `ndd` binary) exposing a REST API on port 8080. Data is persisted to disk in the `NDD_DATA_DIR` directory. The server manages multiple named "indexes," each configured with:

- **Dimension**: The vector size (must match your embedding model output)
- **Space type**: Distance metric (`cosine`, `l2`, `inner_product`)
- **Precision**: Storage quantization (`FLOAT32`, `INT16`, `INT8`)
- **M**: HNSW graph connectivity parameter
- **ef_construction**: Build-time quality parameter

## Installation Methods

### Docker (Recommended)
```yaml
services:
  endee:
    image: endeeio/endee-server:latest
    ports:
      - "8080:8080"
    volumes:
      - endee-data:/data
```

### Build from Source
Supported on Ubuntu 22.04/24.04, Debian 12/13, macOS Apple Silicon, and other Linux distributions. Requires Clang 19, CMake, and build-essential.

```bash
git clone https://github.com/endee-io/endee
cd endee
./install.sh --release --avx2   # For Intel/AMD
./install.sh --release --neon   # For Apple Silicon
./run.sh
```

## Python SDK Usage

```python
from endee import Endee, Precision

# Connect to local server
client = Endee()  # or Endee("your-auth-token")

# Create an index for 384-dimensional embeddings
client.create_index(
    name="documents",
    dimension=384,
    space_type="cosine",
    precision=Precision.INT8
)

# Get index reference
index = client.get_index(name="documents")

# Store vectors with metadata
index.upsert([
    {
        "id": "doc1_chunk0",
        "vector": [0.1, 0.2, ...],  # 384 floats
        "meta": {
            "text": "The original text passage",
            "source": "my_document.pdf",
            "page": 1
        }
    }
])

# Semantic similarity search
results = index.query(vector=[0.15, 0.25, ...], top_k=5)
for r in results:
    print(r["id"], r["similarity"], r["meta"]["text"])

# Delete a specific vector
index.delete("doc1_chunk0")
```

## REST API

All operations are available via HTTP:

```bash
# List indexes
curl http://localhost:8080/api/v1/index/list

# Create index
curl -X POST http://localhost:8080/api/v1/index/create \
  -H "Content-Type: application/json" \
  -d '{"name": "docs", "dimension": 384, "space_type": "cosine"}'

# Upsert vectors
curl -X POST http://localhost:8080/api/v1/index/docs/upsert \
  -H "Content-Type: application/json" \
  -d '{"vectors": [{"id": "v1", "vector": [...]}]}'

# Query
curl -X POST http://localhost:8080/api/v1/index/docs/query \
  -H "Content-Type: application/json" \
  -d '{"vector": [...], "top_k": 5}'
```

## Authentication

Endee supports two modes:

**Open Mode** (default, development): No authentication required. All API calls work without headers.

**Token Mode** (production): Set `NDD_AUTH_TOKEN` environment variable. All API requests must include `Authorization: <token>` header.

## Comparison with Other Databases for RAG

Endee is particularly well-suited for RAG applications because:

1. **Self-hosted**: Data never leaves your infrastructure — critical for private documents
2. **Simple deployment**: Single Docker container, no cluster coordination
3. **Fast retrieval**: HNSW with SIMD gives < 5ms search latency for millions of vectors
4. **Metadata storage**: Store arbitrary JSON metadata alongside vectors for context retrieval
5. **Free and open source**: Apache 2.0 license, no per-query pricing

For a typical RAG workload with 10,000 documents (each split into ~20 chunks = 200,000 vectors at 384 dimensions), Endee requires approximately 75MB of memory for the INT8-quantized index — fitting comfortably on any cloud VM or developer laptop.

## Dashboard

Endee includes a built-in web dashboard accessible at `http://localhost:8080`. The dashboard allows you to:
- View all indexes and their statistics
- Monitor vector count and index health
- Run test queries
- Inspect individual vectors and metadata

## Roadmap and Community

Endee is actively developed by the Endee Labs team. Community contributions are welcome via pull requests and GitHub issues. The project welcomes:
- Performance optimizations
- New CPU target support
- Bug reports with reproduction steps
- Feature requests via GitHub Discussions
