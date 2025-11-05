# Car Manual Q&A System

RAG-based application that answers questions about car manuals using semantic search and LLM responses.

## Features

- Multi-manual support (MG Astor, Tata Tiago)
- Intelligent car detection from queries
- Conversational context memory
- Source citations with page previews
- Two-stage retrieval (vector + reranking)

## Quick Start

```bash
# Install dependencies
python3.12 -m venv venv

pip install -r requirements.txt

# Create .env with OpenAI API key
echo "OPENAI_API_KEY=your_key_here" > utils/.env

# Preprocess manuals (one-time, ~3 minutes)
python preprocess.py

# Run app
streamlit run app.py
```

App opens at `http://localhost:8501`

## Usage Examples

**Direct query:**
```
How to turn on headlights in MG Astor?
```

**Follow-up (context maintained):**
```
What about fog lights?
```

**Ambiguous query:**
```
How to check engine oil?
→ App asks: Which car? MG Astor or Tata Tiago?
```

## Architecture

### Preprocessing Phase

```
PDF Files → PDF Processor → Chunking → Embeddings → ChromaDB
```

**Details:**
- Extract text with PyMuPDF
- Detect car model via GPT-4o-mini
- Split into ~500 token chunks (100 overlap)
- Generate embeddings (all-MiniLM-L6-v2)
- Store in ChromaDB

### Query Phase

```
Query → Car Detection → Vector Search → Reranking → Answer Generation → Response
```

**Details:**
- Detect car with GPT-4o-mini
- Search ChromaDB (top 10)
- Rerank with cross-encoder (top 5)
- Generate answer with GPT-4o-mini
- Display with citations

## Project Structure

```
car-manual-qa/
├── app.py                  # Streamlit interface
├── preprocess.py           # Preprocessing script
├── requirements.txt
├── .env                    # Create this
├── data/manuals/          # PDF files
└── utils/                 # Core modules
    ├── pdf_processor.py   # PDF extraction
    ├── chunking.py        # Text chunking
    ├── embeddings.py      # Embeddings + ChromaDB
    ├── retrieval.py       # Search + reranking
    └── llm.py             # Answer generation
```

## Component Details

**PDF Processor** - PyMuPDF extraction, GPT-4o-mini car detection, font-based heading extraction

**Chunking** - 500 tokens/chunk, 100 overlap, paragraph-aware splitting

**Embeddings** - all-MiniLM-L6-v2 (384-dim), ChromaDB storage

**Retrieval** - Two-stage: vector search + cross-encoder reranking

**LLM** - GPT-4o-mini for answer generation with JSON output

## Testing Modules

```bash
python utils/pdf_processor.py
python utils/chunking.py
python utils/embeddings.py
python utils/retrieval.py
python utils/llm.py
```

## Adding New Manuals

1. Place PDF in `data/manuals/`
2. Run `python preprocess.py`

## Documentation

- **DESIGN.md** - Design rationale and assignment answers