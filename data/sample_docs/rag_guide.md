# Retrieval-Augmented Generation (RAG): Complete Guide

## What is RAG?

Retrieval-Augmented Generation (RAG) is an AI technique that enhances large language model (LLM) responses by retrieving relevant information from an external knowledge base before generating an answer. It combines the generative power of LLMs with the precision of information retrieval systems.

RAG was introduced by Meta AI researchers in 2020 and has become the dominant architecture for building knowledge-intensive AI applications because it addresses two critical LLM limitations: hallucinations and knowledge cutoffs.

## The Problem RAG Solves

### Hallucinations
LLMs sometimes generate confident but factually incorrect statements. Without access to a reliable knowledge source, models "hallucinate" details they weren't trained on or that have changed since training.

### Knowledge Cutoffs
LLMs have a training cutoff date. They cannot answer questions about events, documents, or information that postdates their training without being retrained — an extremely expensive process.

### Private Knowledge
Organizations have internal documents, codebases, and knowledge that LLMs have never seen. RAG lets you query that private knowledge securely without sending it to LLM providers during training.

## The RAG Pipeline

### Step 1: Document Ingestion

Before users can query the system, documents must be processed:

1. **Load** raw documents (PDF, TXT, HTML, code, etc.)
2. **Chunk** documents into smaller passages (typically 200-500 words) with overlap
3. **Embed** each chunk using an embedding model (e.g., all-MiniLM-L6-v2, text-embedding-3-small)
4. **Store** vectors + metadata in a vector database like Endee

Chunking strategy significantly impacts RAG quality. Too-small chunks lose context; too-large chunks dilute relevance. Overlapping chunks (e.g., 50-word overlap) prevent information loss at boundaries.

### Step 2: Retrieval

When a user asks a question:

1. **Embed** the query using the same model used during ingestion
2. **Search** the vector database for the top-K most similar chunks (cosine similarity)
3. **Filter** optionally by metadata (date range, category, author, etc.)
4. **Rank** results by relevance score

The quality of retrieval determines the quality of the generated answer. Poor retrieval (wrong chunks) leads to poor or hallucinated answers even with a powerful LLM.

### Step 3: Generation

Retrieved chunks become the "context" for the LLM:

1. **Construct prompt**: Combine system instructions + retrieved context + user question
2. **Generate**: LLM produces an answer grounded in the provided context
3. **Cite sources**: Include references to which chunks were used
4. **Return**: Deliver answer + citations to the user

## Chunking Strategies

### Fixed-Size Chunking
Split text every N words or characters. Simple and fast but can break sentences.

### Sentence/Paragraph Chunking
Respect natural text boundaries. Better semantic coherence but variable chunk sizes.

### Sliding Window Chunking
Overlapping windows ensure no information falls between chunks. Most common in production.

### Semantic Chunking
Use embeddings to split text at "semantic boundaries" — where meaning changes significantly. Best quality but computationally expensive.

## Embedding Models

The embedding model converts text to vectors. Key considerations:

| Model | Dimensions | Speed | Quality | Cost |
|-------|-----------|-------|---------|------|
| all-MiniLM-L6-v2 | 384 | Very Fast | Good | Free |
| all-mpnet-base-v2 | 768 | Fast | Better | Free |
| text-embedding-3-small | 1536 | API | Great | Paid |
| text-embedding-3-large | 3072 | API | Best | Paid |

For most production RAG systems, all-MiniLM-L6-v2 offers the best speed-quality tradeoff, with 384-dimensional vectors that are fast to search in Endee.

## Advanced RAG Techniques

### HyDE (Hypothetical Document Embeddings)
Instead of embedding the raw query, first use an LLM to generate a hypothetical answer, then embed that. The generated text is closer in embedding space to relevant documents than the question itself.

### Query Expansion
Generate multiple paraphrases of the user query and retrieve for each, then merge results. Improves recall at the cost of latency.

### Re-ranking
After initial retrieval, use a cross-encoder model to re-score top-K results. Cross-encoders are slower but more accurate than bi-encoder embeddings used in initial retrieval.

### Contextual Compression
After retrieval, use an LLM to extract only the relevant sentences from each chunk before passing to the generator. Reduces noise in the context window.

### Agentic RAG
Allow the LLM to iteratively decide when to retrieve more information, what queries to issue, and how to synthesize multi-step reasoning. More powerful but more complex to implement.

## Evaluating RAG Systems

### Retrieval Metrics
- **Recall@K**: Did the correct document appear in the top K results?
- **MRR (Mean Reciprocal Rank)**: How high was the correct document ranked?
- **NDCG**: Normalized Discounted Cumulative Gain for ranked retrieval

### Generation Metrics
- **Faithfulness**: Does the answer use only information from the retrieved context?
- **Answer Relevance**: Does the answer address the question asked?
- **Context Relevance**: Were the retrieved chunks actually relevant to the question?

RAGAS is a popular open-source framework for automatically evaluating all three dimensions.

## Production Considerations

### Latency Budget
- Embedding: 5-20ms (local model)
- Endee vector search: < 5ms (HNSW index)
- LLM generation: 500ms-3s (depends on model and token count)
- Total: ~1-3s for a complete RAG response

### Security
Never store sensitive data (PII, credentials) in plain text in vector database metadata. Encrypt at rest and implement access controls per document collection.

### Freshness
RAG systems need re-indexing when documents change. Design your ingestion pipeline to handle incremental updates (upsert by document ID) rather than full re-indexes.
