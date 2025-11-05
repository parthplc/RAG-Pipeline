"""
PDF Processing Module
Extracts text, page numbers, and headings from car manual PDFs.
Uses LLM for car model detection and font-analysis for heading extraction.
"""

import fitz  # PyMuPDF
import os
import json
from typing import Dict, List, Tuple
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))


def extract_car_model_llm(filename: str, first_pages_text: str) -> Tuple[str, str, str]:
    """
    Use LLM to extract car manufacturer and model from filename and PDF content.
    Falls back to keyword matching if LLM fails.
    Returns: (manufacturer, model, full_name)
    """
    try:
        prompt = f"""Extract the car manufacturer and model name from this information:

Filename: {filename}
First page content: {first_pages_text[:1000]}

Rules:
- Manufacturer: Company name only (e.g., "Tata", "MG", "Honda")
- Model: Car model name only (e.g., "Tiago", "Astor", "City")
- Full name: Combined (e.g., "Tata Tiago", "MG Astor")

Return ONLY a JSON object:
{{"manufacturer": "Tata", "model": "Tiago", "full_name": "Tata Tiago"}}"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=100
        )
        
        result = response.choices[0].message.content.strip()
        result = result.replace('```json', '').replace('```', '').strip()
        data = json.loads(result)
        
        manufacturer = data['manufacturer']
        model = data['model']
        full_name = data['full_name']
        
        return manufacturer, model, full_name
        
    except Exception as e:
        # Fallback to keyword matching
        filename_lower = filename.lower()
        if "astor" in filename_lower:
            return "MG", "Astor", "MG Astor"
        elif "tiago" in filename_lower:
            return "Tata", "Tiago", "Tata Tiago"
        else:
            return "Unknown", "Unknown", "Unknown"


def extract_heading_basic(page) -> str:
    """Extract heading as first non-empty line of the page."""
    text = page.get_text()
    lines = text.split('\n')
    
    for line in lines:
        line = line.strip()
        if line:
            return line[:100]  # Max 100 chars
    
    return "No heading found"


def extract_heading_advanced(page) -> Tuple[str, str]:
    """Extract heading using font-size analysis."""
    blocks = page.get_text("dict")["blocks"]
    
    if not blocks:
        return "No heading found", "low"
    
    # Get all font sizes to calculate baseline
    font_sizes = []
    for block in blocks:
        if block.get("type") == 0:  # Text block
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    font_sizes.append(span.get("size", 0))
    
    if not font_sizes:
        # Fallback to first line
        text = page.get_text()
        first_line = text.split('\n')[0].strip() if text else "No heading"
        return first_line[:100], "low"
    
    baseline_size = sorted(font_sizes)[len(font_sizes) // 2]  # Median
    page_height = page.rect.height
    
    # Rule 1: Bold + large + top of page
    for block in blocks[:5]:
        if block.get("type") == 0:
            y_pos = block.get("bbox", [0, 0, 0, 0])[1]
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    size = span.get("size", 0)
                    text = span.get("text", "").strip()
                    is_bold = span.get("flags", 0) & 2 ** 4
                    
                    if is_bold and size > baseline_size * 1.25 and y_pos < 100 and text:
                        return text[:100], "high"
    
    # Rule 2: ALL CAPS + short + top 20%
    for block in blocks[:5]:
        if block.get("type") == 0:
            y_pos = block.get("bbox", [0, 0, 0, 0])[1]
            for line in block.get("lines", []):
                text = " ".join([span.get("text", "") for span in line.get("spans", [])])
                text = text.strip()
                
                if text and text.isupper() and len(text) < 80 and y_pos < page_height * 0.2:
                    return text[:100], "medium"
    
    # Rule 3: First bold or larger text
    for block in blocks[:3]:
        if block.get("type") == 0:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    size = span.get("size", 0)
                    is_bold = span.get("flags", 0) & 2 ** 4
                    
                    if text and (is_bold or size > baseline_size):
                        return text[:100], "medium"
    
    # Fallback to first line
    text = page.get_text()
    first_line = text.split('\n')[0].strip() if text else "No heading"
    return first_line[:100], "low"


def extract_text_from_pdf(pdf_path: str) -> List[Dict]:
    """Extract text from PDF with page numbers and headings."""
    doc = fitz.open(pdf_path)
    pages_data = []
    
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        
        # Skip empty pages
        if not text.strip():
            continue
        
        # Extract heading
        heading, confidence = extract_heading_advanced(page)
        
        pages_data.append({
            'page_num': page_num,
            'text': text.strip(),
            'heading': heading,
            'heading_confidence': confidence
        })
    
    doc.close()
    return pages_data


def process_pdf(pdf_path: str) -> Dict:
    """
    Complete PDF processing pipeline.
    Returns dict with filename, manufacturer, model, pages data.
    """
    filename = os.path.basename(pdf_path)
    
    # Extract all pages
    pages_data = extract_text_from_pdf(pdf_path)
    
    # Get first 5 pages text for LLM car detection
    first_pages_text = "\n\n".join([p['text'][:500] for p in pages_data[:5]])
    
    # Detect car model using LLM (with fallback)
    manufacturer, model, full_name = extract_car_model_llm(filename, first_pages_text)
    
    # Create car_model_id for filtering
    car_model_id = f"{manufacturer}_{model}".lower().replace(' ', '_')
    
    return {
        'filename': filename,
        'manufacturer': manufacturer,
        'model': model,
        'car_model': car_model_id,
        'car_display_name': full_name,
        'pages': pages_data,
        'total_pages': len(pages_data)
    }


def render_page_as_image(pdf_path: str, page_num: int):
    """
    Render a specific PDF page as image bytes for display.
    
    Args:
        pdf_path: Path to PDF file
        page_num: Page number (1-indexed)
    
    Returns:
        Image bytes in PNG format
    """
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]  # Convert to 0-indexed
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better quality
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes


if __name__ == "__main__":
    # Test with sample PDFs
    test_pdfs = [
        "data/manuals/Astor Manual.pdf",
        "data/manuals/APP-TIAGO-FINAL-OMSB.pdf"
    ]
    
    for pdf_path in test_pdfs:
        if os.path.exists(pdf_path):
            print(f"\nProcessing: {pdf_path}")
            result = process_pdf(pdf_path)
            print(f"  Manufacturer: {result['manufacturer']}")
            print(f"  Model: {result['model']}")
            print(f"  Full Name: {result['car_display_name']}")
            print(f"  Car Model ID: {result['car_model']}")
            print(f"  Pages: {result['total_pages']}")
            
            # Compare heading extraction methods on page 50
            doc = fitz.open(pdf_path)
            page_50 = doc[49]  # 0-indexed
            basic_heading = extract_heading_basic(page_50)
            advanced_heading, conf = extract_heading_advanced(page_50)
            doc.close()
            
            print(f"\n  Page 50 Heading Comparison:")
            print(f"    Basic:    {basic_heading}")
            print(f"    Advanced: {advanced_heading} (confidence: {conf})")
        else:
            print(f"\nFile not found: {pdf_path}")