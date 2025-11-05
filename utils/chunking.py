"""
Text Chunking Module
Splits PDF pages into chunks with overlap for better semantic search.
Uses ~500 tokens per chunk with 100 token overlap.
"""

import re
import sys
from typing import List, Dict


def split_into_paragraphs(text: str) -> List[str]:
    """Split text by double newlines (paragraphs)."""
    paragraphs = re.split(r'\n\s*\n', text)
    return [p.strip() for p in paragraphs if p.strip()]


def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def create_chunks(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """
    Split text into chunks with overlap.
    
    Args:
        text: Input text to chunk
        chunk_size: Target tokens per chunk (default 500)
        overlap: Overlap tokens between chunks (default 100)
    
    Returns:
        List of text chunks
    """
    # Try splitting by paragraphs first
    paragraphs = split_into_paragraphs(text)
    
    chunks = []
    current_chunk = []
    current_tokens = 0
    
    for para in paragraphs:
        para_tokens = len(para) // 4  # 1 token ≈ 4 chars
        
        # If paragraph itself is too large, split by sentences
        if para_tokens > chunk_size:
            sentences = split_into_sentences(para)
            for sent in sentences:
                sent_tokens = len(sent) // 4
                
                if current_tokens + sent_tokens > chunk_size and current_chunk:
                    # Save current chunk
                    chunks.append(' '.join(current_chunk))
                    
                    # Keep last part for overlap
                    overlap_text = ' '.join(current_chunk)
                    overlap_tokens = len(overlap_text) // 4
                    
                    if overlap_tokens > overlap:
                        # Trim to overlap size
                        overlap_sentences = split_into_sentences(overlap_text)
                        current_chunk = overlap_sentences[-2:] if len(overlap_sentences) > 1 else overlap_sentences
                    else:
                        current_chunk = [overlap_text]
                    
                    current_tokens = len(' '.join(current_chunk)) // 4
                
                current_chunk.append(sent)
                current_tokens += sent_tokens
        else:
            # Add whole paragraph
            if current_tokens + para_tokens > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                
                # Keep overlap
                overlap_text = ' '.join(current_chunk)
                overlap_tokens = len(overlap_text) // 4
                
                if overlap_tokens > overlap:
                    overlap_paras = split_into_paragraphs(overlap_text)
                    current_chunk = [overlap_paras[-1]] if overlap_paras else []
                else:
                    current_chunk = [overlap_text]
                
                current_tokens = len(' '.join(current_chunk)) // 4
            
            current_chunk.append(para)
            current_tokens += para_tokens
    
    # Add final chunk
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks


def chunk_pdf_pages(pdf_data: Dict, chunk_size: int = 500, overlap: int = 100) -> List[Dict]:
    """
    Chunk PDF pages data into smaller pieces with metadata.
    
    Args:
        pdf_data: Output from pdf_processor.process_pdf()
        chunk_size: Target tokens per chunk
        overlap: Overlap tokens
    
    Returns:
        List of chunks with metadata
    """
    all_chunks = []
    pages = pdf_data['pages']
    
    # Process pages one by one
    for page in pages:
        page_text = page['text']
        
        # Create chunks from this page
        text_chunks = create_chunks(page_text, chunk_size, overlap)
        
        # Add metadata to each chunk
        for chunk_text in text_chunks:
            all_chunks.append({
                'text': chunk_text,
                'page_range': str(page['page_num']),
                'car_model': pdf_data['car_model'],
                'car_display_name': pdf_data['car_display_name'],
                'manufacturer': pdf_data['manufacturer'],
                'model': pdf_data['model'],
                'heading': page['heading'],
                'heading_confidence': page.get('heading_confidence', 'low')
            })
    
    return all_chunks


if __name__ == "__main__":
    # Test chunking with sample PDF
    sys.path.append('.')
    from pdf_processor import process_pdf
    
    test_pdf = "data/manuals/Astor Manual.pdf"
    
    print(f"Processing and chunking: {test_pdf}\n")
    
    # Process PDF
    pdf_data = process_pdf(test_pdf)
    print(f"Total pages: {pdf_data['total_pages']}")
    
    # Chunk it
    chunks = chunk_pdf_pages(pdf_data, chunk_size=500, overlap=100)
    
    print(f"Total chunks created: {len(chunks)}\n")
    
    # Show first 3 chunks
    print("Sample chunks:")
    for i, chunk in enumerate(chunks[:5], 1):
        print(f"\nChunk {i}:")
        print(f"  Manufacturer: {chunk['manufacturer']}")
        print(f"  Model: {chunk['model']}")
        print(f"  Car Model ID: {chunk['car_model']}")
        print(f"  Full Name: {chunk['car_display_name']}")
        print(f"  Page Number: {chunk['page_range']}")
        print(f"  Heading: {chunk['heading']} (confidence: {chunk['heading_confidence']})")
        print(f"  Text preview: {chunk['text'][:]}...")