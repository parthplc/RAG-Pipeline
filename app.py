"""
Car Manual Q&A Streamlit App
Ask questions about MG Astor and Tata Tiago manuals.
"""

import streamlit as st
import sys
import os
import time
sys.path.append('utils')

from retrieval import retrieve_relevant_chunks, detect_and_clarify_car, get_available_cars
from llm import generate_answer
from pdf_processor import render_page_as_image


# Cache for database queries (5 min TTL)
_cache = {'car_ids': None, 'pdf_map': None, 'timestamp': 0, 'ttl': 300}


def get_available_car_ids():
    """Get available car IDs from ChromaDB with caching."""
    now = time.time()
    if _cache['car_ids'] and (now - _cache['timestamp']) < _cache['ttl']:
        return _cache['car_ids']
    
    try:
        cars = get_available_cars()
        car_ids = {car['id'] for car in cars}
        _cache['car_ids'] = car_ids
        _cache['timestamp'] = now
        return car_ids
    except:
        return _cache['car_ids'] or {'mg_astor', 'tata_tiago'}


def get_pdf_map():
    """Get PDF filename mapping with caching."""
    now = time.time()
    if _cache['pdf_map'] and (now - _cache['timestamp']) < _cache['ttl']:
        return _cache['pdf_map']
    
    try:
        manuals_dir = 'data/manuals'
        if os.path.exists(manuals_dir):
            pdf_files = {f.lower(): f for f in os.listdir(manuals_dir) if f.endswith('.pdf')}
            pdf_map = {}
            
            for car_id in get_available_car_ids():
                for key, filename in pdf_files.items():
                    if 'astor' in key and 'astor' in car_id:
                        pdf_map['mg_astor'] = filename
                    elif 'tiago' in key and 'tiago' in car_id:
                        pdf_map['tata_tiago'] = filename
            
            _cache['pdf_map'] = pdf_map
            return pdf_map
    except:
        pass
    
    return {'mg_astor': 'Astor Manual.pdf', 'tata_tiago': 'APP-TIAGO-FINAL-OMSB.pdf'}


def validate_car_model(car_model):
    """Check if car model exists in database."""
    return car_model in get_available_car_ids()


def render_sources(result, chunks):
    """Render source documents with page previews."""
    pdf_map = get_pdf_map()
    used_indices = result.get('used_source_indices', [])
    
    for i, source in enumerate(result['sources'], 1):
        st.markdown(f"**{i}.** {source['car']} - Page {source['page']} - *{source['heading']}*")
        
        chunk_idx = used_indices[i-1] if i-1 < len(used_indices) else 0
        car_model_key = chunks[chunk_idx]['car_model'] if chunk_idx < len(chunks) else None
        pdf_filename = pdf_map.get(car_model_key)
        
        if pdf_filename:
            pdf_path = os.path.join('data', 'manuals', pdf_filename)
            page_num = int(source['page'].split('-')[0])
            
            try:
                img_bytes = render_page_as_image(pdf_path, page_num)
                st.image(img_bytes, caption=f"Page {page_num}", use_container_width=True)
            except Exception as e:
                st.caption(f"Could not render page image: {e}")
        
        st.divider()


def process_query(query, car_model):
    """Single unified query processing function."""
    car_display = car_model.replace('_', ' ').title()
    
    # Validate model exists
    if not validate_car_model(car_model):
        return f"❌ Manual is not available for {car_display}."
    
    # Search database
    chunks = retrieve_relevant_chunks(query, car_model, top_k=5)
    
    if not chunks:
        return f"❌ I couldn't find relevant information in the {car_display} manual."
    
    # Generate answer
    result = generate_answer(query, chunks)
    car_display = chunks[0]['car_display_name'] if chunks else car_display
    response = f"**{car_display}:** {result['answer']}"
    
    st.markdown(response)
    
    # Show sources
    with st.expander("📄 View Sources"):
        render_sources(result, chunks)
    
    return response


# Page config
st.set_page_config(page_title="Car Manual Assistant", page_icon="🚗", layout="centered")

st.title("🚗 Car Manual Q&A Assistant")
st.markdown("Ask questions about **MG Astor** or **Tata Tiago** manuals")

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'last_car' not in st.session_state:
    st.session_state.last_car = None
if 'pending_query' not in st.session_state:
    st.session_state.pending_query = None

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question (e.g., 'How to turn on headlights in MG Astor?')"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Process query
    with st.chat_message("assistant"):
        with st.spinner("Searching manual..."):
            detection = detect_and_clarify_car(prompt)
            car_model = detection['car_model_id']
            status = detection['status']
            
            # Handle based on detection status
            if status == 'not_found':
                # Unknown car or invalid combination
                st.session_state.last_car = None
                st.session_state.pending_query = None
                response = f"❌ {detection['message']}"
                st.markdown(response)
            
            elif status == 'need_model':
                # Need clarification - save query and wait
                st.session_state.pending_query = prompt
                response = f"⚠️ {detection['message']}"
                st.markdown(response)
            
            elif status == 'complete' and st.session_state.pending_query:
                # User provided missing info - process pending query
                original_query = st.session_state.pending_query
                st.info(f"🔍 Processing your earlier question: '{original_query}'")
                st.session_state.pending_query = None
                st.session_state.last_car = car_model
                response = process_query(original_query, car_model)
            
            elif status == 'complete' and car_model:
                # Complete detection - process query
                st.session_state.last_car = car_model
                response = process_query(prompt, car_model)
            
            else:
                # No detection - try memory or ask
                if st.session_state.last_car:
                    car_model = st.session_state.last_car
                    st.info(f"ℹ️ Using context from previous question: **{car_model.replace('_', ' ').title()}**")
                    response = process_query(prompt, car_model)
                else:
                    st.session_state.pending_query = prompt
                    response = "⚠️ Please specify which car manual: **MG Astor** or **Tata Tiago**?"
                    st.markdown(response)
            
            st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This app answers questions from:
    - **MG Astor** manual
    - **Tata Tiago** manual
    
    **Example questions:**
    - How to turn on headlights in MG Astor?
    - What engine oil to use in Tiago?
    - How to adjust mirrors in Astor?
    """)
    
    st.divider()
    
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.last_car = None
        st.session_state.pending_query = None
        st.rerun()