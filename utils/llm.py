"""
LLM Module
Uses OpenAI GPT-4o-mini to generate answers from retrieved chunks with citations.
"""

import os
from openai import OpenAI
from typing import List, Dict
from dotenv import load_dotenv
import json

load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))


def generate_answer(query: str, chunks: List[Dict]) -> Dict:
    """
    Generate answer using LLM based on retrieved chunks.
    
    Args:
        query: User question
        chunks: Retrieved chunks from retrieval.py
    
    Returns:
        Dict with 'answer', 'sources', and 'used_source_indices'
    """
    if not chunks:
        return {
            'answer': "I couldn't find relevant information in the manual to answer this question.",
            'sources': [],
            'used_source_indices': []
        }
    
    # Build context from chunks
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i}] Manual: {chunk['car_display_name']}, "
            f"Page: {chunk['page_range']}, Section: {chunk['heading']}\n"
            f"Content: {chunk['text']}\n"
        )
    
    context = "\n".join(context_parts)
    
    # Create prompt
    prompt = f"""You are a helpful car manual assistant.

Context from Manual:
---
{context}
---

User Question: {query}

Instructions:
1. Answer ONLY using the provided context above
2. If the context doesn't contain the answer, say "I couldn't find this information in the manual"
3. Be concise and direct
4. Note which source numbers you used in your answer

Return ONLY a valid JSON object in this exact format (no markdown, no extra text):
{{
  "answer": "your detailed answer here",
  "sources_used": [1, 3]
}}

The sources_used array should contain ONLY the source numbers you actually referenced in your answer."""

    # Call OpenAI
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a car manual assistant. Return only valid JSON."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=500
    )
    
    result_text = response.choices[0].message.content.strip()
    
    # Remove markdown code blocks if present
    result_text = result_text.replace('```json', '').replace('```', '').strip()
    
    try:
        result = json.loads(result_text)
        answer_text = result.get('answer', '')
        used_source_nums = result.get('sources_used', [])
        used_indices = [int(n) - 1 for n in used_source_nums if isinstance(n, int) and 0 < n <= len(chunks)]
    except json.JSONDecodeError:
        # Fallback if JSON parsing fails
        answer_text = result_text
        used_indices = list(range(min(3, len(chunks))))
    
    # Get only used sources
    used_sources = [
        {
            'car': chunks[i]['car_display_name'],
            'page': chunks[i]['page_range'],
            'heading': chunks[i]['heading']
        }
        for i in used_indices if i < len(chunks)
    ]
    
    return {
        'answer': answer_text,
        'sources': used_sources,
        'used_source_indices': used_indices
    }


if __name__ == "__main__":
    # Test with sample query
    import sys
    sys.path.append('.')
    from retrieval import retrieve_relevant_chunks, detect_car_from_query
    
    test_query = "How to turn on headlights in MG Astor?"
    
    print(f"Query: {test_query}\n")
    
    # Detect car and retrieve
    car_model = detect_car_from_query(test_query)
    chunks = retrieve_relevant_chunks(test_query, car_model, top_k=3)
    
    print(f"Retrieved {len(chunks)} chunks\n")
    
    # Generate answer
    result = generate_answer(test_query, chunks)
    
    print("="*80)
    print("ANSWER:")
    print("="*80)
    print(result['answer'])
    print("\n" + "="*80)