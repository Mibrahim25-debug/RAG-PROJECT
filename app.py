import streamlit as st
from src.config import FAISS_DB_PATH
from src.ingest import load_and_chunk_document
from src.embed import create_or_load_vector_db
from src.generate import build_rag_chain

# 1. Page Configuration
st.set_page_config(page_title="Enterprise RAG Agent", layout="centered")
st.title("Graph Language Model Research Assistant")
st.markdown("Ask me anything about the underlying technical documentation. I will analyze the data and provide accurate, hallucination-free answers.")

# 2. Cache the Backend Initialization
# The @st.cache_resource decorator ensures the AI only loads the PDF and database ONCE,
# instead of reloading every time you type a new message.
@st.cache_resource
def initialize_backend():
    with st.spinner("Connecting to local vector database and mounting AI..."):
        chunks = load_and_chunk_document()
        vector_db = create_or_load_vector_db(chunks, FAISS_DB_PATH)
        rag_chain = build_rag_chain(vector_db)
        return rag_chain

# Mount the backend
rag_chain = initialize_backend()

# 3. Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Add a greeting message from the AI
    st.session_state.messages.append({
        "role": "assistant", 
        "content": "Graph Language Model research paper. What would you like to know?"
    })

# 4. Display Previous Messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 5. Handle New User Input
if prompt := st.chat_input("Ask a question about the document..."):
    
    # Display user message instantly
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generate and display AI response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing document vectors..."):
            try:
                # Fire the query into your LangChain backend
                response = rag_chain.invoke({"input": prompt})
                answer = response["answer"]
                
                # Display the answer
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Pipeline Error: {e}")