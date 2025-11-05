# Design Decisions

## 1. Input Design: Parsing and Storage

### PDF Parsing - PyMuPDF

**Choice:** PyMuPDF (fitz) for text extraction

**Reasoning:**
- Fast extraction with accurate reading order
- Font metadata access for heading detection
- Built-in page rendering for citations

**Alternatives tested:**
- IBM Docling: Slow performance, poor results for car manuals
- PDFPlumber/PyPDF2: Either too slow or low extraction quality

**Future improvement:** We could use more advance ways, seprating table extraction and text and merging them.

---

### Heading Extraction

**Method:** Font analysis with three-tier fallback
1. Bold + large font + top position → high confidence
2. ALL CAPS + short + top 20% → medium confidence  
3. First line → low confidence

**Current use:** Stored as metadata, not yet used in retrieval

**Purpose:** Demonstrates metadata awareness for future optimization. Section-aware retrieval could improve relevance (e.g., prioritize "Safety Features" section for airbag queries).

**Future enhancement:** Integrate heading context into retrieval ranking or implement hierarchical search.

---

### Car Model Detection

**Method:** GPT-4o-mini analyzes filename + first page content

**Advantages:**
- Handles naming variations ("Tata Motors" → "Tata")
- Works with new manuals without code changes
- Robust to different formats

**Fallback:** Keyword matching if API unavailable

**Future optimization:** Fine-tune smaller model (Llama-3-8B) for cost reduction at scale, or build rule-based system if consistent patterns emerge.

---

### Storage - ChromaDB

**Choice:** ChromaDB with persistent local storage

**Key benefits:**
- Embedded database (no server setup)
- Built-in HNSW indexing for fast similarity search
- Metadata filtering (essential for car-specific queries)
- Simple Python API

**Storage schema:**
```python
{
    'documents': chunk_text,
    'embeddings': 384-dim vectors,
    'metadata': {
        'car_model': 'mg_astor',
        'page_range': '42',
        'heading': 'Exterior Lights',
        'heading_confidence': 'high'
    }
}
```

**Scaling path:**
- 2-10 PDFs: ChromaDB (current)
- 10-50 PDFs: PostgreSQL + pgvector
- 50+ PDFs: Pinecone/Weaviate

---

### Text Chunking

**Strategy:** 500 tokens per chunk, 100 token overlap, paragraph-aware splitting

**Parameters rationale:**

**500 tokens:**
- Captures 1-2 paragraphs (natural semantic unit)
- Fits embedding model context window
- Balances specificity with context preservation

**100 token overlap (20%):**
- Prevents information loss at boundaries
- Captures cross-boundary queries
- Industry-standard overlap ratio

**Paragraph-first approach:**
- Respects manual's natural structure
- Preserves semantic coherence
- Superior to arbitrary character splits

**Future:** Semantic chunking (split at topic changes) or hierarchical chunking (document → section → paragraph).

---

### Tabular Data (Future Scope)

**Current state:** Text-only extraction handles most queries

**Gap:** Tables (specifications, maintenance schedules) not fully supported

**Planned approach:**
- Detect tables with PyMuPDF/Camelot
- Store as structured JSON with metadata
- Implement table-specific retrieval for numerical queries
- Consider multimodal embeddings (text + structure)


## 2. Output Design: Response Structure and Consistency

### Response Structure

**Format:** JSON with answer, sources, and source tracking

```json
{
    "answer": "To turn on headlights...",
    "sources": [{"car": "MG Astor", "page": "87", "heading": "Lights"}],
    "used_source_indices": [0, 2]
}
```

**Benefit:** Consistent output, enables downstream processing, machine-readable.

---

### Citation Strategy

**Three levels:**
1. **Text citation:** "MG Astor - Page 87 - Exterior Lights"
2. **Used sources only:** Shows chunks LLM actually referenced (not all retrieved)
3. **Visual preview:** Renders PDF page image for verification

**Purpose:** Transparency and verifiability.

**Future:** We could also provided highlighted section even inside the page as per requirement.
---

### Handling Incomplete Queries

**Conversation memory with multi-stage detection:**

| Scenario | Example | Behavior |
|----------|---------|----------|
| Full info | "Headlights in MG Astor?" | Process immediately |
| Manufacturer only | "Oil check in Tata?" | Ask: "Which model? Tiago?" |
| No car | "Adjust mirrors?" | Ask: "MG Astor or Tata Tiago?" |
| Invalid combo | "Start Tata Astor?" | "Manual not available" |
| Follow-up | "What about fog lights?" | Uses remembered car context |

**Edge cases handled:**
- Multiple manufacturers with same model
- Invalid manufacturer/model pairs
- Context switching between cars
- Missing context in follow-ups

---

### Response Consistency

**Hallucination prevention:**
- Prompt constraint: "Answer ONLY from provided context"
- JSON schema enforcement
- Explicit fallback: "I don't know" if insufficient info
- Temperature 0.2 for deterministic output

---

### Quality Controls

**Three-tier validation:**
1. **Retrieval:** Cross-encoder reranking (+15-20% relevance)
2. **Generation:** Low temperature + explicit instructions
3. **Citations:** Track actual sources used, not just retrieved



## 3. Scalability Considerations

### 3.1 Current Scale vs. Future Scale

**Current implementation:**
- 2 PDFs (~400 pages)
- Single-user Streamlit app

### 3.2 Storage Optimizations

#### Current Approach: Local ChromaDB

**Pros:**
- Zero setup complexity
- No network latency
- Free to operate

**Cons:**
- Single-machine limit
- No concurrent access
- No backup/replication

#### Scaling Path:

**10-50 manuals:**
```
ChromaDB → PostgreSQL + pgvector
- Keep local-first approach
- Add SQL persistence
- Enable backups
```

**50-million manuals:**
```
Pinecone / Qdrant / Weaviate / Milvus
- Dedicated vector database
- Cloud-hosted
- Built-in scaling
```


### 3.3 Input Processing Optimizations

#### Current: Sequential processing

```python
for pdf_file in pdf_files:
    pdf_data = process_pdf(pdf_path)      # ~30s per PDF
    chunks = chunk_pdf_pages(pdf_data)    # ~5s
    embeddings = generate_embeddings()     # ~60s per PDF
```

**Total time:** O(n) where n = number of PDFs

#### Future Optimization 1: Parallel Processing

```python
from multiprocessing import Pool

with Pool(processes=4) as pool:
    results = pool.map(process_single_pdf, pdf_files)
```

**Speedup:** ~4x on 4-core machine

#### Future Optimization 2: Incremental Updates

```python
def preprocess_manuals(force_reprocess=False):
    existing_pdfs = get_processed_pdfs_from_chromadb()
    new_pdfs = [p for p in pdf_files if p not in existing_pdfs]
    # Only process new PDFs
```

**Benefit:** Add new manuals without reprocessing everything

#### Future Optimization 3: Batch Embedding Generation

```python
# Current: Process PDFs one at a time
# Optimized: Accumulate all chunks, then embed in one batch

all_chunks = []
for pdf in pdfs:
    all_chunks.extend(process_pdf(pdf))

embeddings = model.encode(all_chunks, batch_size=32)
```

**Speedup:** Better GPU utilization

### 3.4 Future Search Optimizations

#### Current Performance

```
Query → Embedding (50ms)
     → Vector search (100ms)    # HNSW index
     → Reranking (300ms)        # Cross-encoder
     → LLM call (2000ms)        # GPT-4o-mini
     → Total: ~2.5 seconds
```

#### Future Optimization 1: Caching

```python
@lru_cache(maxsize=100)
def retrieve_relevant_chunks(query, car_model):
    """Cache recent queries"""
```

**Benefit:** Instant response for repeated queries

#### Future Optimization 2: Approximate Search

```python
# Current: Exact HNSW search (100ms for 2k chunks)
# Scale: Approximate search (50ms for 100k chunks)

collection.query(
    n_results=10,
    include=['distances']  # Skip full document retrieval initially
)
```

#### Future Optimization 3: Skip Reranking for Simple Queries

```python
def should_rerank(query, initial_scores):
    # If top result has high confidence, skip reranking
    if initial_scores[0] > 0.85:
        return False
    return True
```

**Savings:** 300ms per query for obvious matches

#### Optimization 4: Parallel LLM Calls

For multi-document queries:
```python
import asyncio

async def parallel_answer_generation(queries):
    tasks = [generate_answer_async(q) for q in queries]
    return await asyncio.gather(*tasks)
```

## 4. Technology Stack Rationale

### 4.1 Why These Specific Technologies?

#### Sentence-Transformers: `all-MiniLM-L6-v2`

**Specifications:**
- 384 dimensions
- 22M parameters
- 120MB model size

**Why this model?**
- ✅ Best balance of speed/quality for English text
- ✅ Trained on 1B+ sentence pairs
- ✅ Works well on technical documentation
- ✅ Fast inference (~50ms per query)

**Alternatives:**
- Multiple test and benchamrk could be checked based on which we could check what works best for us.

#### Cross-Encoder: `ms-marco-MiniLM-L-6-v2`

**Why reranking?**
- Bi-encoders (used for initial search) can miss nuances
- Cross-encoders see query + document together
- +15-20% relevance improvement in testing

**Cost:**
- 300ms latency (only on top 10 results)
- Significant quality gain

**Alternative:** Skip reranking for simple queries (future optimization)

#### GPT-4o-mini for Answer Generation

**Why not open-source?**

**Decision:** GPT-4o-mini for prototype/MVP
- API simplicity
- Excellent instruction following
- JSON output reliability

**Future:** Consider Llama-3-70B on dedicated GPU for cost savings at scale


