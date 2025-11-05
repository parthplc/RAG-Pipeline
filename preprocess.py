"""
Preprocessing Script
Processes all PDFs in data/manuals/ and builds ChromaDB with embeddings.
Run this once before starting the Streamlit app.
"""

import os
import sys
sys.path.append('utils')

from pdf_processor import process_pdf
from chunking import chunk_pdf_pages
from embeddings import initialize_chromadb, add_chunks_to_chromadb, get_collection_stats


def preprocess_manuals(manuals_dir: str = "data/manuals"):
    """Process all PDF manuals and store in ChromaDB."""
    
    # Get all PDF files
    pdf_files = [f for f in os.listdir(manuals_dir) if f.endswith('.pdf')]
    
    if not pdf_files:
        print(f"No PDF files found in {manuals_dir}")
        return
    
    print(f"Found {len(pdf_files)} PDF(s) to process\n")
    
    # Initialize ChromaDB
    print("Initializing ChromaDB...")
    collection = initialize_chromadb()
    
    # Process each PDF
    for pdf_file in pdf_files:
        pdf_path = os.path.join(manuals_dir, pdf_file)
        
        print(f"\n{'='*80}")
        print(f"Processing: {pdf_file}")
        print('='*80)
        
        # Extract and chunk
        pdf_data = process_pdf(pdf_path)
        print(f"  Extracted {pdf_data['total_pages']} pages")
        print(f"  Car: {pdf_data['car_display_name']} ({pdf_data['car_model']})")
        
        chunks = chunk_pdf_pages(pdf_data)
        print(f"  Created {len(chunks)} chunks")
        
        # Add to ChromaDB
        add_chunks_to_chromadb(collection, chunks)
    
    # Show final stats
    print(f"\n{'='*80}")
    print("PREPROCESSING COMPLETE")
    print('='*80)
    
    stats = get_collection_stats(collection)
    print(f"Total chunks in database: {stats['total_chunks']}")
    print(f"Collection: {stats['collection_name']}")
    print("\nYou can now run the Streamlit app:")
    print("  streamlit run app.py")


if __name__ == "__main__":
    preprocess_manuals()