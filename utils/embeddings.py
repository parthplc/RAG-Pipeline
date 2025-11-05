"""
Embeddings Module
Generates embeddings using sentence-transformers and stores in ChromaDB.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import os


# Initialize embedding model (global to avoid reloading)
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')


def initialize_chromadb(persist_directory: str = ".chromadb") -> chromadb.Collection:
    """
    Initialize ChromaDB client and collection.
    
    Args:
        persist_directory: Directory to store ChromaDB data
    
    Returns:
        ChromaDB collection
    """
    client = chromadb.PersistentClient(path=persist_directory)
    
    # Get or create collection
    collection = client.get_or_create_collection(
        name="car_manuals",
        metadata={"description": "Car manual chunks with embeddings"}
    )
    
    return collection


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for list of texts.
    
    Args:
        texts: List of text strings
    
    Returns:
        List of embedding vectors
    """
    embeddings = embedding_model.encode(texts, show_progress_bar=True)
    return embeddings.tolist()


def add_chunks_to_chromadb(collection: chromadb.Collection, chunks: List[Dict]) -> None:
    """
    Add chunks with embeddings to ChromaDB.
    
    Args:
        collection: ChromaDB collection
        chunks: List of chunk dicts from chunking.py
    """
    if not chunks:
        return
    
    # Extract texts for embedding
    texts = [chunk['text'] for chunk in chunks]
    
    # Generate embeddings
    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = generate_embeddings(texts)
    
    # Prepare metadata (exclude 'text' field)
    metadatas = []
    for chunk in chunks:
        metadatas.append({
            'page_range': chunk['page_range'],
            'car_model': chunk['car_model'],
            'car_display_name': chunk['car_display_name'],
            'manufacturer': chunk['manufacturer'],
            'model': chunk['model'],
            'heading': chunk['heading'],
            'heading_confidence': chunk['heading_confidence']
        })
    
    # Generate IDs
    ids = [f"{chunks[0]['car_model']}_chunk_{i}" for i in range(len(chunks))]
    
    # Add to ChromaDB
    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )
    
    print(f"Added {len(chunks)} chunks to ChromaDB")


def get_collection_stats(collection: chromadb.Collection) -> Dict:
    """Get statistics about the collection."""
    count = collection.count()
    return {
        'total_chunks': count,
        'collection_name': collection.name
    }


if __name__ == "__main__":
    # Test with sample chunks
    import sys
    sys.path.append('.')
    from pdf_processor import process_pdf
    from chunking import chunk_pdf_pages
    
    print("Initializing ChromaDB...")
    collection = initialize_chromadb()
    
    # Process and chunk a PDF
    test_pdf = "data/manuals/Astor Manual.pdf"
    print(f"\nProcessing: {test_pdf}")
    
    pdf_data = process_pdf(test_pdf)
    chunks = chunk_pdf_pages(pdf_data)
    
    print(f"Created {len(chunks)} chunks")
    
    # Add to ChromaDB
    add_chunks_to_chromadb(collection, chunks)
    
    # Show stats
    stats = get_collection_stats(collection)
    print(f"\nChromaDB Stats:")
    print(f"  Total chunks: {stats['total_chunks']}")
    print(f"  Collection: {stats['collection_name']}")
    
    # Test retrieval
    print("\nTesting retrieval with sample query...")
    results = collection.query(
        query_texts=["How to turn on headlights?"],
        n_results=3
    )
    
    print("\nTop 3 results:")
    for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0]), 1):
        print(f"\n{i}. Page {metadata['page_range']} - {metadata['heading']}")
        print(f"   {doc[:]}...")