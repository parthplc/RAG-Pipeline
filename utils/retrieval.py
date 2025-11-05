"""
Retrieval Module
Vector search with ChromaDB + cross-encoder reranking for better results.
"""

import chromadb
import json
import os
from sentence_transformers import SentenceTransformer, CrossEncoder
from typing import List, Dict, Optional
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))


# Load models (global to avoid reloading)
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')


def get_chromadb_collection(persist_directory: str = ".chromadb") -> chromadb.Collection:
    """Get ChromaDB collection."""
    client = chromadb.PersistentClient(path=persist_directory)
    collection = client.get_collection(name="car_manuals")
    return collection


def get_available_cars() -> List[Dict]:
    """Get list of cars from ChromaDB metadata."""
    try:
        collection = get_chromadb_collection()
        results = collection.get(limit=1000)
        
        cars = {}
        for metadata in results['metadatas']:
            car_id = metadata['car_model']
            if car_id not in cars:
                cars[car_id] = {
                    'manufacturer': metadata['manufacturer'],
                    'model': metadata['model'],
                    'id': car_id
                }
        
        return list(cars.values())
    except:
        # Fallback
        return [
            {"manufacturer": "MG", "model": "Astor", "id": "mg_astor"},
            {"manufacturer": "Tata", "model": "Tiago", "id": "tata_tiago"}
        ]


def detect_and_clarify_car(query: str) -> Dict:
    """
    Use LLM to detect manufacturer and model from query.
    
    Returns:
        {
            'status': 'complete'|'need_model'|'not_found',
            'manufacturer': str or None,
            'model': str or None,
            'car_model_id': str or None,
            'message': str
        }
    """
    available_cars = get_available_cars()
    
    prompt = f"""Available car manuals:
{json.dumps(available_cars, indent=2)}

User query: "{query}"

Detect if query mentions car manufacturer and/or model. Extract the actual names mentioned.

Return ONLY valid JSON:
{{
  "manufacturer": "manufacturer name as string" or null,
  "model": "model name as string" or null
}}

Examples:
- "MG Astor" → {{"manufacturer": "MG", "model": "Astor"}}
- "Mahindra Thar" → {{"manufacturer": "Mahindra", "model": "Thar"}}
- "Honda City" → {{"manufacturer": "Honda", "model": "City"}}
- "just MG" → {{"manufacturer": "MG", "model": null}}
- "headlights" → {{"manufacturer": null, "model": null}}

Match variations: "tata motors"="Tata", "mg motor"="MG"."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": "Detect car info. Return only JSON."}, 
                     {"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=100
        )
        
        result_text = response.choices[0].message.content.strip().replace('```json', '').replace('```', '').strip()
        result = json.loads(result_text)
        
        manufacturer = result.get('manufacturer')
        model = result.get('model')
        
        # Both manufacturer and model provided
        if manufacturer and model:
            # Validate exact match in available cars
            car_model_id = next((c['id'] for c in available_cars 
                               if c['manufacturer'].lower() == manufacturer.lower() 
                               and c['model'].lower() == model.lower()), None)
            
            if car_model_id:
                # Valid combination exists
                return {'status': 'complete', 'manufacturer': manufacturer, 'model': model, 
                       'car_model_id': car_model_id, 'message': ''}
            else:
                # Invalid combination (e.g., "Tata Astor" or "MG City")
                return {'status': 'not_found', 'manufacturer': manufacturer, 'model': model,
                       'car_model_id': None, 'message': f'Manual not available for {manufacturer} {model}.'}
        
        # Only manufacturer provided
        if manufacturer and not model:
            # Check if manufacturer exists
            models = [c['model'] for c in available_cars if c['manufacturer'].lower() == manufacturer.lower()]
            if models:
                # Valid manufacturer, need model
                return {'status': 'need_model', 'manufacturer': manufacturer, 'model': None,
                       'car_model_id': None, 'message': f"Which {manufacturer} model? Available: {', '.join(models)}"}
            else:
                # Unknown manufacturer
                return {'status': 'not_found', 'manufacturer': manufacturer, 'model': None,
                       'car_model_id': None, 'message': f'Manual not available for {manufacturer}.'}
        
        # Only model provided
        if model and not manufacturer:
            # Check if model exists and is unique
            matches = [c for c in available_cars if c['model'].lower() == model.lower()]
            if len(matches) == 1:
                # Unique model, can infer manufacturer
                match = matches[0]
                return {'status': 'complete', 'manufacturer': match['manufacturer'], 
                       'model': model, 'car_model_id': match['id'], 'message': ''}
            elif len(matches) > 1:
                # Multiple manufacturers have this model
                manufacturers = [m['manufacturer'] for m in matches]
                return {'status': 'need_model', 'manufacturer': None, 'model': model,
                       'car_model_id': None, 'message': f"Which manufacturer? Available: {', '.join(manufacturers)}"}
            else:
                # Unknown model
                return {'status': 'not_found', 'manufacturer': None, 'model': model,
                       'car_model_id': None, 'message': f'Manual not available for {model}.'}
        
        # Nothing detected
        return {'status': 'not_found', 'manufacturer': None, 'model': None,
               'car_model_id': None, 'message': 'Please specify which car manual: MG Astor or Tata Tiago?'}
    except:
        return {'status': 'not_found', 'manufacturer': None, 'model': None,
               'car_model_id': None, 'message': 'Please specify: MG Astor or Tata Tiago?'}


def detect_car_from_query(query: str) -> Optional[str]:
    """
    Simple keyword-based car detection from query.
    
    Returns:
        car_model_id (e.g., "mg_astor") or None
    """
    query_lower = query.lower()
    
    if "astor" in query_lower or "mg" in query_lower:
        return "mg_astor"
    elif "tiago" in query_lower or "tata" in query_lower:
        return "tata_tiago"
    
    return None


def search_chunks(
    query: str,
    collection: chromadb.Collection,
    car_model: Optional[str] = None,
    n_results: int = 10
) -> List[Dict]:
    """
    Stage 1: Vector search in ChromaDB.
    
    Args:
        query: User query
        collection: ChromaDB collection
        car_model: Filter by car model (e.g., "mg_astor")
        n_results: Number of results to retrieve
    
    Returns:
        List of chunks with metadata
    """
    # Build filter
    where_filter = {"car_model": car_model} if car_model else None
    
    # Search
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter
    )
    
    # Format results
    chunks = []
    for doc, metadata in zip(results['documents'][0], results['metadatas'][0]):
        chunks.append({
            'text': doc,
            'page_range': metadata['page_range'],
            'car_model': metadata['car_model'],
            'car_display_name': metadata['car_display_name'],
            'manufacturer': metadata['manufacturer'],
            'model': metadata['model'],
            'heading': metadata['heading']
        })
    
    return chunks


def rerank_chunks(query: str, chunks: List[Dict], top_k: int = 5) -> List[Dict]:
    """
    Stage 2: Rerank using cross-encoder.
    
    Args:
        query: User query
        chunks: Results from search_chunks()
        top_k: Number of top results to return
    
    Returns:
        Reranked chunks (best first)
    """
    if not chunks:
        return []
    
    # Prepare query-document pairs
    pairs = [[query, chunk['text']] for chunk in chunks]
    
    # Get relevance scores
    scores = reranker.predict(pairs)
    
    # Sort by score (descending)
    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    
    # Return top_k
    return [chunk for chunk, score in ranked[:top_k]]


def retrieve_relevant_chunks(
    query: str,
    car_model: Optional[str] = None,
    top_k: int = 5
) -> List[Dict]:
    """
    Complete retrieval pipeline: search + rerank.
    
    Args:
        query: User query
        car_model: Optional car model filter
        top_k: Number of final results
    
    Returns:
        Top relevant chunks
    """
    collection = get_chromadb_collection()
    
    # Stage 1: Vector search (get more for reranking)
    chunks = search_chunks(query, collection, car_model, n_results=10)
    
    # Stage 2: Rerank
    reranked = rerank_chunks(query, chunks, top_k=top_k)
    
    return reranked


if __name__ == "__main__":
    # Test retrieval
    test_queries = [
        "How to turn on headlights in MG Astor?",
        "What engine oil to use in Tiago?",
        "How to adjust mirrors?"
    ]
    
    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print('='*80)
        
        # Detect car
        car_model = detect_car_from_query(query)
        print(f"Detected car: {car_model or 'None'}")
        
        # Retrieve
        chunks = retrieve_relevant_chunks(query, car_model, top_k=3)
        
        print(f"\nTop {len(chunks)} results:")
        for i, chunk in enumerate(chunks, 1):
            print(f"\n{i}. {chunk['car_display_name']} - Page {chunk['page_range']}")
            print(f"   Heading: {chunk['heading']}")
            print(f"   Text: {chunk['text'][:200]}...")
